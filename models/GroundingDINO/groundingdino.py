# ------------------------------------------------------------------------
# Grounding DINO
# url: https://github.com/IDEA-Research/GroundingDINO
# Copyright (c) 2023 IDEA. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Conditional DETR model and criterion classes.
# Copyright (c) 2021 Microsoft. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Modified from DETR (https://github.com/facebookresearch/detr)
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from Deformable DETR (https://github.com/fundamentalvision/Deformable-DETR)
# Copyright (c) 2020 SenseTime. All Rights Reserved.
# ------------------------------------------------------------------------
import copy
import math
from collections import Counter
from tokenize import tokenize
from typing import List

import numpy as np
import torch
import torch.nn.functional as F
from numpy import linalg as LA
from scipy.sparse import csgraph
from sklearn.cluster import SpectralClustering
from torch import nn
from torchvision.ops.boxes import nms

from groundingdino.util import box_ops, get_tokenlizer
from groundingdino.util.misc import (
    NestedTensor,
    get_world_size,
    inverse_sigmoid,
    is_dist_avail_and_initialized,
    nested_tensor_from_tensor_list,
)
from models.GroundingDINO.density_head import generate_gt_density
from models.GroundingDINO.dm_count_loss import (
    OT_Loss_Variable,
    gen_discrete_map,
    gen_discrete_downsampled,
    downsample_discrete,
)
from models.GroundingDINO.generalized_loss import GeneralizedLoss

from ..registry import MODULE_BUILD_FUNCS
from .backbone import build_backbone
from .bertwarper import (
    BertModelWarper,
    generate_masks_with_special_tokens_and_transfer_map,
)
from .doq import detach_tensor_container
from .matcher import build_matcher
from .positional_encoding_loca import PositionalEncodingsFixed
from .transformer import build_transformer
from .transformer_loca import TransformerEncoder
from .utils import MLP, ContrastiveEmbed


class ExemplarSelector(nn.Module):
    def __init__(self, max_added_num=8, egv=0.1, topk_num=20):
        super().__init__()
        self.max_added_num = max_added_num
        self.enc_out_class_embed = ContrastiveEmbed()
        self.cos = nn.CosineSimilarity(dim=-1, eps=1e-6)
        self.egv = egv
        self.topk = topk_num

    def eigenDecomposition(self, A):
        """
        References:
        https://papers.nips.cc/paper/2619-self-tuning-spectral-clustering.pdf
        http://www.kyb.mpg.de/fileadmin/user_upload/files/publications/attachments/Luxburg07_tutorial_4488%5b0%5d.pdf
        """
        threshold = self.egv
        clusters = []
        for a in A:
            L = csgraph.laplacian(a, normed=True)
            eigenvalues, eigenvectors = LA.eig(L)

            diffs = np.diff(eigenvalues)
            index_largest_gap = np.argsort(diffs)[::-1][:5]

            n_clusters = []

            for i in index_largest_gap:
                if diffs[i] > threshold:
                    n_clusters.append(i)
            nb_clusters = np.array(n_clusters) + 1
            clusters.append(nb_clusters[:2])

        return clusters

    def get_largest_cluster_indices(self, labels):
        """
        Get the index of the largest number of clusters in each batch

        Args:
        - labels: List of labels with shape [batch_size, length].

        Returns:
        - selected_indices: A list of indices of the largest clusters for each batch.
        """
        selected_indices = []

        for label_list in labels:
            # Calculate the frequency of each label
            label_counts = Counter(label_list)

            # Find the most frequent label
            most_common_label, _ = label_counts.most_common(1)[0]

            # Get all indexes of the cluster
            largest_cluster_indices = [
                i for i, label in enumerate(label_list) if label == most_common_label
            ]
            selected_indices.append(largest_cluster_indices)

        return selected_indices

    def batch_indexing_tensor(self, extra_small_indices, index_list):
        selected_elements = []

        for batch_indices, indices_to_select in zip(extra_small_indices, index_list):
            selected_elements_batch = batch_indices[indices_to_select]
            selected_elements.append(selected_elements_batch)

        return selected_elements

    def forward(self, srcs, label_dict):
        selected_exemplars_features = []

        def get_max_score_indice(src):
            bs, c, h, w = src.shape
            src = src.reshape(bs, c, h * w).transpose(-1, -2)
            embed_similarity_scores = self.enc_out_class_embed(src, label_dict).max(-1)[
                0
            ]

            max_scores, max_indices = torch.topk(
                embed_similarity_scores, self.topk, dim=1
            )

            return src, max_scores[:, 0], max_indices

        src0, extra_small_scores, extra_small_indices = get_max_score_indice(srcs[0])
        src1, small_scores, small_indices = get_max_score_indice(srcs[1])
        src2, medium_scores, medium_indices = get_max_score_indice(srcs[2])
        src3, large_scores, large_indices = get_max_score_indice(srcs[3])

        features = [
            torch.gather(
                src0, dim=1, index=extra_small_indices.unsqueeze(-1).expand(-1, -1, 256)
            ),
            torch.gather(
                src1, dim=1, index=small_indices.unsqueeze(-1).expand(-1, -1, 256)
            ),
            torch.gather(
                src2, dim=1, index=medium_indices.unsqueeze(-1).expand(-1, -1, 256)
            ),
            torch.gather(
                src3, dim=1, index=large_indices.unsqueeze(-1).expand(-1, -1, 256)
            ),
        ]

        clustered_indices = []

        for feature in features:
            feature = feature / feature.norm(p=2, dim=2, keepdim=True)
            similarity_matrix = (
                torch.bmm(feature, feature.transpose(1, 2)).detach().cpu().numpy()
            )
            similarity_matrix[similarity_matrix < 0] = 0

            clusters = self.eigenDecomposition(similarity_matrix)
            labels = []
            n_clusters = [max(k) for k in clusters]
            for similarity, n_cluster in zip(similarity_matrix, n_clusters):
                spectral = SpectralClustering(
                    n_clusters=n_cluster, affinity="precomputed"
                )
                label = spectral.fit_predict(similarity)
                labels.append(label)
            cluster_labels = self.get_largest_cluster_indices(labels)
            clustered_indices.append(cluster_labels)

        extra_small_indices = self.batch_indexing_tensor(
            extra_small_indices, clustered_indices[0]
        )
        small_indices = self.batch_indexing_tensor(small_indices, clustered_indices[1])
        medium_indices = self.batch_indexing_tensor(
            medium_indices, clustered_indices[2]
        )
        large_indices = self.batch_indexing_tensor(large_indices, clustered_indices[3])

        for bs_index, (
            extra_small_score,
            small_score,
            medium_score,
            large_score,
            extra_small_indice,
            small_indice,
            medium_indice,
            large_indice,
        ) in enumerate(
            zip(
                extra_small_scores,
                small_scores,
                medium_scores,
                large_scores,
                extra_small_indices,
                small_indices,
                medium_indices,
                large_indices,
            )
        ):
            total_score = extra_small_score + small_score + medium_score + large_score
            extra_small_num = int(
                max(self.max_added_num * extra_small_score / total_score, 1)
            )
            small_num = int(max(self.max_added_num * small_score / total_score, 1))
            medium_num = int(max(self.max_added_num * medium_score / total_score, 1))
            large_num = int(max(self.max_added_num * large_score / total_score, 1))

            remaining_num = self.max_added_num - (
                extra_small_num + small_num + medium_num + large_num
            )

            scores = [extra_small_score, small_score, medium_score, large_score]
            nums = [extra_small_num, small_num, medium_num, large_num]

            max_score_index = scores.index(
                max(scores)
            )  # Find the index with the highest score

            nums[max_score_index] += remaining_num

            # update num
            extra_small_num, small_num, medium_num, large_num = nums

            extra_small_indice = extra_small_indice[:extra_small_num]
            small_indice = small_indice[:small_num]
            medium_indice = medium_indice[:medium_num]
            large_indice = large_indice[:large_num]

            selected_features0 = (
                src0[bs_index, extra_small_indice, :].mean(dim=0).unsqueeze(0)
            )
            selected_features1 = (
                src1[bs_index, small_indice, :].mean(dim=0).unsqueeze(0)
            )
            selected_features2 = (
                src2[bs_index, medium_indice, :].mean(dim=0).unsqueeze(0)
            )
            selected_features3 = (
                src3[bs_index, large_indice, :].mean(dim=0).unsqueeze(0)
            )

            stacked_features = torch.cat(
                [
                    selected_features0,
                    selected_features1,
                    selected_features2,
                    selected_features3,
                ],
                dim=0,
            )
            selected_exemplars_features.append(stacked_features)

        exemplar_tokens = torch.stack(selected_exemplars_features, dim=0)
        return exemplar_tokens


class GroundingDINO(nn.Module):
    """This is the Cross-Attention Detector module that performs object detection"""

    def __init__(
        self,
        backbone,
        transformer,
        num_queries,
        aux_loss=False,
        iter_update=False,
        query_dim=2,
        num_feature_levels=1,
        nheads=8,
        # two stage
        two_stage_type="no",  # ['no', 'standard']
        dec_pred_bbox_embed_share=True,
        two_stage_class_embed_share=True,
        two_stage_bbox_embed_share=True,
        num_patterns=0,
        dn_number=100,
        dn_box_noise_scale=0.4,
        dn_label_noise_ratio=0.5,
        dn_labelbook_size=100,
        text_encoder_type="bert-base-uncased",
        sub_sentence_present=True,
        max_text_len=256,
    ):
        """Initializes the model.
        Parameters:
            backbone: torch module of the backbone to be used. See backbone.py
            transformer: torch module of the transformer architecture. See transformer.py
            num_queries: number of object queries, ie detection slot. This is the maximal number of objects
                         Conditional DETR can detect in a single image. For COCO, we recommend 100 queries.
            aux_loss: True if auxiliary decoding losses (loss at each decoder layer) are to be used.
        """
        super().__init__()
        self.exemplar_selector = ExemplarSelector(max_added_num=18, topk_num=15)
        self.num_queries = num_queries
        self.transformer = transformer
        self.hidden_dim = hidden_dim = transformer.d_model
        self.num_feature_levels = num_feature_levels
        self.nheads = nheads
        self.max_text_len = max_text_len
        self.sub_sentence_present = sub_sentence_present

        # setting query dim
        self.query_dim = query_dim
        assert query_dim == 4

        # visual exemplar cropping
        self.feature_map_proj = nn.Conv2d((256 + 512 + 1024), hidden_dim, kernel_size=1)
        self.feature_map_encoder = TransformerEncoder(
            3, hidden_dim, 8, 0.1, 1e-5, 8, True, nn.GELU, True
        )
        self.feature_map_pos_embed = PositionalEncodingsFixed(hidden_dim)

        # for dn training
        self.num_patterns = num_patterns
        self.dn_number = dn_number
        self.dn_box_noise_scale = dn_box_noise_scale
        self.dn_label_noise_ratio = dn_label_noise_ratio
        self.dn_labelbook_size = dn_labelbook_size

        # bert
        self.tokenizer = get_tokenlizer.get_tokenlizer(text_encoder_type)
        self.bert = get_tokenlizer.get_pretrained_language_model(text_encoder_type)
        self.bert.pooler.dense.weight.requires_grad_(False)
        self.bert.pooler.dense.bias.requires_grad_(False)
        self.bert = BertModelWarper(bert_model=self.bert)

        self.feat_map = nn.Linear(
            self.bert.config.hidden_size, self.hidden_dim, bias=True
        )
        nn.init.constant_(self.feat_map.bias.data, 0)
        nn.init.xavier_uniform_(self.feat_map.weight.data)
        # freeze

        # special tokens
        self.specical_tokens = self.tokenizer.convert_tokens_to_ids(
            ["[CLS]", "[SEP]", ".", "?"]
        )

        # prepare input projection layers
        if num_feature_levels > 1:
            num_backbone_outs = len(backbone.num_channels)
            input_proj_list = []
            for _ in range(num_backbone_outs):
                in_channels = backbone.num_channels[_]
                input_proj_list.append(
                    nn.Sequential(
                        nn.Conv2d(in_channels, hidden_dim, kernel_size=1),
                        nn.GroupNorm(32, hidden_dim),
                    )
                )
            for _ in range(num_feature_levels - num_backbone_outs):
                input_proj_list.append(
                    nn.Sequential(
                        nn.Conv2d(
                            in_channels, hidden_dim, kernel_size=3, stride=2, padding=1
                        ),
                        nn.GroupNorm(32, hidden_dim),
                    )
                )
                in_channels = hidden_dim
            self.input_proj = nn.ModuleList(input_proj_list)
        else:
            assert two_stage_type == "no", (
                "two_stage_type should be no if num_feature_levels=1 !!!"
            )
            self.input_proj = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Conv2d(backbone.num_channels[-1], hidden_dim, kernel_size=1),
                        nn.GroupNorm(32, hidden_dim),
                    )
                ]
            )

        self.backbone = backbone
        self.aux_loss = aux_loss
        self.box_pred_damping = box_pred_damping = None

        self.iter_update = iter_update
        assert iter_update, "Why not iter_update?"

        # prepare pred layers
        self.dec_pred_bbox_embed_share = dec_pred_bbox_embed_share
        # prepare class & box embed
        _class_embed = ContrastiveEmbed(max_text_len=self.max_text_len)

        _bbox_embed = MLP(hidden_dim, hidden_dim, 4, 3)
        nn.init.constant_(_bbox_embed.layers[-1].weight.data, 0)
        nn.init.constant_(_bbox_embed.layers[-1].bias.data, 0)

        if dec_pred_bbox_embed_share:
            box_embed_layerlist = [
                _bbox_embed for i in range(transformer.num_decoder_layers)
            ]
        else:
            box_embed_layerlist = [
                copy.deepcopy(_bbox_embed)
                for i in range(transformer.num_decoder_layers)
            ]
        class_embed_layerlist = [
            _class_embed for i in range(transformer.num_decoder_layers)
        ]
        self.bbox_embed = nn.ModuleList(box_embed_layerlist)
        self.class_embed = nn.ModuleList(class_embed_layerlist)
        self.transformer.decoder.bbox_embed = self.bbox_embed
        self.transformer.decoder.class_embed = self.class_embed

        # two stage
        self.two_stage_type = two_stage_type
        assert two_stage_type in [
            "no",
            "standard",
        ], "unknown param {} of two_stage_type".format(two_stage_type)
        if two_stage_type != "no":
            if two_stage_bbox_embed_share:
                assert dec_pred_bbox_embed_share
                self.transformer.enc_out_bbox_embed = _bbox_embed
            else:
                self.transformer.enc_out_bbox_embed = copy.deepcopy(_bbox_embed)

            if two_stage_class_embed_share:
                assert dec_pred_bbox_embed_share
                self.transformer.enc_out_class_embed = _class_embed
            else:
                self.transformer.enc_out_class_embed = copy.deepcopy(_class_embed)

            self.refpoint_embed = None

        self._reset_parameters()

    def _reset_parameters(self):
        # init input_proj
        for proj in self.input_proj:
            nn.init.xavier_uniform_(proj[0].weight, gain=1)
            nn.init.constant_(proj[0].bias, 0)

    def init_ref_points(self, use_num_queries):
        self.refpoint_embed = nn.Embedding(use_num_queries, self.query_dim)

    def get_label_embeddingv2(self, cap_list, device):
        tokenized = self.tokenizer(cap_list, padding="longest", return_tensors="pt").to(
            device
        )
        special_tokens = [token for token in self.specical_tokens]
        special_tokens.append(0)
        (
            text_self_attention_masks,
            position_ids,
            cate_to_token_mask_list,
        ) = generate_masks_with_special_tokens_and_transfer_map(
            tokenized, special_tokens, self.tokenizer
        )

        if text_self_attention_masks.shape[1] > self.max_text_len:
            text_self_attention_masks = text_self_attention_masks[
                :, : self.max_text_len, : self.max_text_len
            ]
            position_ids = position_ids[:, : self.max_text_len]
            tokenized["input_ids"] = tokenized["input_ids"][:, : self.max_text_len]
            tokenized["attention_mask"] = tokenized["attention_mask"][
                :, : self.max_text_len
            ]
            tokenized["token_type_ids"] = tokenized["token_type_ids"][
                :, : self.max_text_len
            ]

        # extract text embeddings
        if self.sub_sentence_present:
            tokenized_for_encoder = {
                k: v for k, v in tokenized.items() if k != "attention_mask"
            }
            tokenized_for_encoder["attention_mask"] = text_self_attention_masks
            tokenized_for_encoder["position_ids"] = position_ids
        else:
            tokenized_for_encoder = tokenized

        bert_output = self.bert(**tokenized_for_encoder)  # bs, 195, 768

        encoded_text = self.feat_map(
            bert_output["last_hidden_state"]
        )  # bs, 195, d_model
        text_token_mask = tokenized.attention_mask.bool()  # bs, 195
        # text_token_mask: True for nomask, False for mask
        # text_self_attention_masks: True for nomask, False for mask

        if encoded_text.shape[1] > self.max_text_len:
            encoded_text = encoded_text[:, : self.max_text_len, :]
            text_token_mask = text_token_mask[:, : self.max_text_len]
            position_ids = position_ids[:, : self.max_text_len]
            text_self_attention_masks = text_self_attention_masks[
                :, : self.max_text_len, : self.max_text_len
            ]

        label_dict = {
            "encoded_text": encoded_text,  # bs, 195, d_model
            "text_token_mask": text_token_mask,  # bs, 195
            "position_ids": position_ids,  # bs, 195
            "text_self_attention_masks": text_self_attention_masks,  # bs, 195,195
        }
        return label_dict

    def add_exemplar_tokens(self, tokenized, text_dict, exemplar_tokens, labels):
        input_ids = tokenized["input_ids"]

        device = input_ids.device
        new_input_ids = []
        encoded_text = text_dict["encoded_text"]
        new_encoded_text = []
        text_token_mask = text_dict["text_token_mask"]
        new_text_token_mask = []
        position_ids = text_dict["position_ids"]
        text_self_attention_masks = text_dict["text_self_attention_masks"]

        for sample_ind in range(len(labels)):
            label = labels[sample_ind][0]
            exemplars = exemplar_tokens[sample_ind]
            label_count = -1
            assert len(input_ids[sample_ind]) == len(position_ids[sample_ind])
            for token_ind in range(len(input_ids[sample_ind])):
                input_id = input_ids[sample_ind][token_ind]
                if (input_id not in self.specical_tokens) and (
                    token_ind == 0
                    or (input_ids[sample_ind][token_ind - 1] in self.specical_tokens)
                ):
                    label_count += 1
                if label_count == label:
                    # Get the index where to insert the exemplar tokens.
                    ind_to_insert_exemplar = token_ind
                    while (
                        input_ids[sample_ind][ind_to_insert_exemplar]
                        not in self.specical_tokens
                    ):
                        ind_to_insert_exemplar += 1
                    break

            # * token indicates exemplar.
            new_input_ids.append(
                torch.cat(
                    [
                        input_ids[sample_ind][:ind_to_insert_exemplar],
                        torch.tensor([1008] * exemplars.shape[0]).to(device),
                        input_ids[sample_ind][ind_to_insert_exemplar:],
                    ]
                )
            )
            new_encoded_text.append(
                torch.cat(
                    [
                        encoded_text[sample_ind][:ind_to_insert_exemplar, :],
                        exemplars,
                        encoded_text[sample_ind][ind_to_insert_exemplar:, :],
                    ]
                )
            )
            new_text_token_mask.append(
                torch.full((len(new_input_ids[sample_ind]),), True).to(device)
            )

        tokenized["input_ids"] = torch.stack(new_input_ids)

        text_self_attention_masks, position_ids, _ = (
            generate_masks_with_special_tokens_and_transfer_map(
                tokenized, self.specical_tokens, None
            )
        )

        return {
            "encoded_text": torch.stack(new_encoded_text),
            "text_token_mask": torch.stack(new_text_token_mask),
            "position_ids": position_ids,
            "text_self_attention_masks": text_self_attention_masks,
        }

    def forward(
        self,
        samples: NestedTensor,
        labels,
        label_list,
        targets: List = None,
        **kw,
    ):
        """The forward expects a NestedTensor, which consists of:
           - samples.tensor: batched images, of shape [batch_size x 3 x H x W]
           - samples.mask: a binary mask of shape [batch_size x H x W], containing 1 on padded pixels

        It returns a dict with the following elements:
           - "pred_logits": the classification logits (including no-object) for all queries.
                            Shape= [batch_size x num_queries x num_classes]
           - "pred_boxes": The normalized boxes coordinates for all queries, represented as
                           (center_x, center_y, width, height). These values are normalized in [0, 1],
                           relative to the size of each individual image (disregarding possible padding).
                           See PostProcess for information on how to retrieve the unnormalized bounding box.
           - "aux_outputs": Optional, only returned when auxilary losses are activated. It is a list of
                            dictionnaries containing the two above keys for each decoder layer.
        """

        if targets is None:
            captions = kw["captions"]
        else:
            captions = [t["caption"] for t in targets]
        # encoder texts

        tokenized = self.tokenizer(captions, padding="longest", return_tensors="pt").to(
            samples.device
        )

        one_hot_token = tokenized

        (
            text_self_attention_masks,
            position_ids,
            cate_to_token_mask_list,
        ) = generate_masks_with_special_tokens_and_transfer_map(
            tokenized, self.specical_tokens, self.tokenizer
        )

        if text_self_attention_masks.shape[1] > self.max_text_len:
            text_self_attention_masks = text_self_attention_masks[
                :, : self.max_text_len, : self.max_text_len
            ]
            position_ids = position_ids[:, : self.max_text_len]
            tokenized["input_ids"] = tokenized["input_ids"][:, : self.max_text_len]
            tokenized["attention_mask"] = tokenized["attention_mask"][
                :, : self.max_text_len
            ]
            tokenized["token_type_ids"] = tokenized["token_type_ids"][
                :, : self.max_text_len
            ]

        # extract text embeddings
        if self.sub_sentence_present:
            tokenized_for_encoder = {
                k: v for k, v in tokenized.items() if k != "attention_mask"
            }
            tokenized_for_encoder["attention_mask"] = text_self_attention_masks
            tokenized_for_encoder["position_ids"] = position_ids
        else:
            tokenized_for_encoder = tokenized

        bert_output = self.bert(**tokenized_for_encoder)  # bs, 195, 768

        encoded_text = self.feat_map(
            bert_output["last_hidden_state"]
        )  # bs, 195, d_model
        text_token_mask = tokenized.attention_mask.bool()  # bs, 195
        # text_token_mask: True for nomask, False for mask
        # text_self_attention_masks: True for nomask, False for mask

        if encoded_text.shape[1] > self.max_text_len:
            encoded_text = encoded_text[:, : self.max_text_len, :]
            text_token_mask = text_token_mask[:, : self.max_text_len]
            position_ids = position_ids[:, : self.max_text_len]
            text_self_attention_masks = text_self_attention_masks[
                :, : self.max_text_len, : self.max_text_len
            ]

        text_dict = {
            "encoded_text": encoded_text,  # bs, 195, d_model
            "text_token_mask": text_token_mask,  # bs, 195
            "position_ids": position_ids,  # bs, 195
            "text_self_attention_masks": text_self_attention_masks,  # bs, 195,195
        }

        if isinstance(samples, (list, torch.Tensor)):
            samples = nested_tensor_from_tensor_list(samples)
        features, poss = self.backbone(samples)
        srcs = []
        masks = []
        for l, feat in enumerate(features):
            src, mask = feat.decompose()
            srcs.append(self.input_proj[l](src))
            masks.append(mask)
            assert mask is not None
        if self.num_feature_levels > len(srcs):
            _len_srcs = len(srcs)
            for l in range(_len_srcs, self.num_feature_levels):
                if l == _len_srcs:
                    src = self.input_proj[l](features[-1].tensors)
                else:
                    src = self.input_proj[l](srcs[-1])
                m = samples.mask
                mask = F.interpolate(m[None].float(), size=src.shape[-2:]).to(
                    torch.bool
                )[0]
                pos_l = self.backbone[1](NestedTensor(src, mask)).to(src.dtype)
                srcs.append(src)
                masks.append(mask)
                poss.append(pos_l)

        label_dict = self.get_label_embeddingv2(label_list, samples.device)
        exemplar_tokens = self.exemplar_selector(srcs, label_dict)
        text_dict = self.add_exemplar_tokens(
            tokenized, text_dict, exemplar_tokens, labels
        )

        input_query_bbox = input_query_label = attn_mask = dn_meta = None
        (
            hs,
            reference,
            hs_enc,
            ref_enc,
            init_box_proposal,
            density_feats,
            density_map,
            doq_out,
        ) = self.transformer(
            srcs,
            masks,
            input_query_bbox,
            poss,
            input_query_label,
            attn_mask,
            text_dict,
        )

        # deformable-detr-like anchor update
        outputs_coord_list = []
        for dec_lid, (layer_ref_sig, layer_bbox_embed, layer_hs) in enumerate(
            zip(reference[:-1], self.bbox_embed, hs)
        ):
            layer_delta_unsig = layer_bbox_embed(layer_hs)
            layer_outputs_unsig = layer_delta_unsig + inverse_sigmoid(layer_ref_sig)
            layer_outputs_unsig = layer_outputs_unsig.sigmoid()
            outputs_coord_list.append(layer_outputs_unsig)
        outputs_coord_list = torch.stack(outputs_coord_list)

        outputs_class = torch.stack(
            [
                layer_cls_embed(layer_hs, text_dict)
                for layer_cls_embed, layer_hs in zip(self.class_embed, hs)
            ]
        )

        out = {"pred_logits": outputs_class[-1], "pred_boxes": outputs_coord_list[-1]}
        out["density_map"] = density_map  # (bs, 1, H/8, W/8)
        out["density_feats"] = density_feats  # (bs, 256, H/8, W/8)
        if doq_out is not None:
            out["doq_out"] = doq_out

        # Used to calculate losses
        bs, len_td = text_dict["text_token_mask"].shape
        out["text_mask"] = torch.zeros(bs, self.max_text_len, dtype=torch.bool).to(
            samples.device
        )
        for b in range(bs):
            for j in range(len_td):
                if text_dict["text_token_mask"][b][j] == True:
                    out["text_mask"][b][j] = True

        # for intermediate outputs
        if self.aux_loss:
            out["aux_outputs"] = self._set_aux_loss(outputs_class, outputs_coord_list)
        out["token"] = one_hot_token
        out["max_text_len"] = self.max_text_len
        # # for encoder output
        if hs_enc is not None:
            # prepare intermediate outputs
            interm_coord = ref_enc[-1]
            interm_class = self.transformer.enc_out_class_embed(hs_enc[-1], text_dict)
            out["interm_outputs"] = {
                "pred_logits": interm_class,
                "pred_boxes": interm_coord,
            }
            out["interm_outputs_for_matching_pre"] = {
                "pred_logits": interm_class,
                "pred_boxes": init_box_proposal,
            }

        return out

    @torch.jit.unused
    def _set_aux_loss(self, outputs_class, outputs_coord):
        # this is a workaround to make torchscript happy, as torchscript
        # doesn't support dictionary with non-homogeneous values, such
        # as a dict having both a Tensor and a list.
        return [
            {"pred_logits": a, "pred_boxes": b}
            for a, b in zip(outputs_class[:-1], outputs_coord[:-1])
        ]


class SetCriterion(nn.Module):
    def __init__(
        self,
        matcher,
        weight_dict,
        focal_alpha,
        focal_gamma,
        losses,
        dm_ot_reg: float = 10.0,
        dm_ot_iter: int = 100,
        dm_stride: int = 8,
        dm_norm_cood: bool = False,
        dm_device=None,
        gl_tau: float = 0.1,
        gl_blur: float = 0.01,
        gl_reach: float = 0.5,
        gl_scaling: float = 0.5,
        gl_p: float = 1.0,
        gl_cost: str = "per",
        gl_d_point: str = "l1",
        gl_d_pixel: str = "l2",
        gl_norm_mode: str = "unit",
        doq_cls_loss_type: str = "logit_scale",
        doq_consistency_alpha: float = 0.75,
        doq_apply_cls_loss: bool = True,
        doq_consistency_scope: str = "interm",
        doq_consistency_quality_type: str = "box_iou",
        doq_consistency_point_sigma: float = 0.1,
    ):
        """Create the criterion.
        Parameters:
            matcher: module able to compute a matching between targets and proposals
            weight_dict: dict containing as key the names of the losses and as values their relative weight.
            losses: list of all the losses to be applied. See get_loss for list of available losses.
            focal_alpha: alpha in Focal Loss
            doq_cls_loss_type: Encoder DOQ objective, either "logit_scale" or
                "localization_consistency".
            doq_consistency_alpha: Negative-token varifocal weight used by
                "localization_consistency".
            doq_apply_cls_loss: If False, the classification loss ignores DOQ
                outputs and behaves as if DOQ were disabled.
            doq_consistency_scope: Stage scope for "localization_consistency",
                either "interm" (encoder only) or "all" (encoder and all decoder layers).
            doq_consistency_quality_type: Quality target metric for
                "localization_consistency": "box_iou", "point_exp", or "point_gaussian".
            doq_consistency_point_sigma: Normalized center-distance scale for
                "point_exp" and "point_gaussian".

        DM-Count loss parameters (only used when `loss_dm` weight > 0):
            dm_ot_reg: Sinkhorn entropic regularization strength.
            dm_ot_iter: Sinkhorn iterations.
            dm_stride: density-map stride relative to the original image (8 for CountSE).
            dm_norm_cood: if True, normalize coordinates to [-1, 1] in the OT cost matrix.
            dm_device: device for the OT loss internals (defaults to CPU; moved on first call).

        Generalized Loss parameters (only used when `loss_generalized` weight > 0):
            gl_tau: Regularization weight for point and pixel losses.
            gl_blur: Entropy temperature (epsilon = blur^p).
            gl_reach: Marginal relaxation scale (rho = reach^p).
            gl_scaling: Multi-scale geometric contraction factor.
            gl_p: Ground metric exponent.
            gl_cost: Ground cost metric ('per', 'exp', or 'euclidean').
            gl_d_point: Dot marginal divergence ('l1' or 'l2').
            gl_d_pixel: Pixel marginal divergence ('l1' or 'l2').
            gl_norm_mode: Coordinate normalization mode ('unit' or 'vendor').
        """
        super().__init__()
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.losses = losses
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        if doq_cls_loss_type not in {"logit_scale", "localization_consistency"}:
            raise ValueError(f"Unknown DOQ classification loss type: {doq_cls_loss_type}")
        if doq_consistency_scope not in {"interm", "all"}:
            raise ValueError(f"Unknown DOQ consistency scope: {doq_consistency_scope}")
        if doq_consistency_quality_type not in {"box_iou", "point_exp", "point_gaussian"}:
            raise ValueError(
                f"Unknown DOQ consistency quality type: {doq_consistency_quality_type}"
            )
        try:
            point_sigma = float(doq_consistency_point_sigma)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid doq_consistency_point_sigma={doq_consistency_point_sigma!r}; "
                "expected finite value > 0."
            ) from exc
        if not math.isfinite(point_sigma) or point_sigma <= 0.0:
            raise ValueError(
                f"Invalid doq_consistency_point_sigma={doq_consistency_point_sigma!r}; "
                "expected finite value > 0."
            )
        self.doq_cls_loss_type = doq_cls_loss_type
        self.doq_consistency_alpha = float(doq_consistency_alpha)
        self.doq_apply_cls_loss = bool(doq_apply_cls_loss)
        self.doq_consistency_scope = doq_consistency_scope
        self.doq_consistency_quality_type = doq_consistency_quality_type
        self.doq_consistency_point_sigma = point_sigma

        # DM-Count distribution-matching loss components.
        self.dm_stride = dm_stride
        self.ot_loss = OT_Loss_Variable(
            stride=dm_stride,
            norm_cood=dm_norm_cood,
            device=dm_device,
            num_of_iter_in_ot=dm_ot_iter,
            reg=dm_ot_reg,
        )
        self.tv_loss = nn.L1Loss(reduction="none")

        # Generalized Loss (Wan et al., CVPR 2021)
        self.generalized_loss = GeneralizedLoss(
            stride=dm_stride,
            tau=gl_tau,
            blur=gl_blur,
            reach=gl_reach,
            scaling=gl_scaling,
            p=gl_p,
            cost_type=gl_cost,
            d_point=gl_d_point,
            d_pixel=gl_d_pixel,
            norm_mode=gl_norm_mode,
        )

    @torch.no_grad()
    def loss_cardinality(self, outputs, targets, indices, num_boxes):
        """Compute the cardinality error, ie the absolute error in the number of predicted non-empty boxes
        This is not really a loss, it is intended for logging purposes only. It doesn't propagate gradients
        """

        pred_logits = outputs["pred_logits"]
        device = pred_logits.device
        tgt_lengths = torch.as_tensor(
            [len(v["labels"]) for v in targets], device=device
        )
        # Count the number of predictions that are NOT "no-object" (which is the last class)
        card_pred = (pred_logits.argmax(-1) != pred_logits.shape[-1] - 1).sum(1)
        card_err = F.l1_loss(card_pred.float(), tgt_lengths.float())
        losses = {"cardinality_error": card_err}
        return losses

    def loss_boxes(self, outputs, targets, indices, num_boxes):
        """Compute the losses related to the bounding boxes, the L1 regression loss and the GIoU loss
        targets dicts must contain the key "boxes" containing a tensor of dim [nb_target_boxes, 4]
        The target boxes are expected in format (center_x, center_y, w, h), normalized by the image size.
        """
        assert "pred_boxes" in outputs
        idx = self._get_src_permutation_idx(indices)
        src_boxes = outputs["pred_boxes"][idx]
        target_boxes = torch.cat(
            [t["boxes"][i] for t, (_, i) in zip(targets, indices)], dim=0
        )

        loss_bbox = F.l1_loss(src_boxes[:, :2], target_boxes[:, :2], reduction="none")

        losses = {}
        losses["loss_bbox"] = loss_bbox.sum() / num_boxes

        loss_giou = 1 - torch.diag(
            box_ops.generalized_box_iou(
                box_ops.box_cxcywh_to_xyxy(src_boxes),
                box_ops.box_cxcywh_to_xyxy(target_boxes),
            )
        )
        losses["loss_giou"] = loss_giou.sum() / num_boxes

        # calculate the x,y and h,w loss
        with torch.no_grad():
            losses["loss_xy"] = loss_bbox[..., :2].sum() / num_boxes
            losses["loss_hw"] = loss_bbox[..., 2:].sum() / num_boxes

        return losses

    def token_sigmoid_binary_focal_loss(self, outputs, targets, indices, num_boxes):
        pred_logits = outputs["pred_logits"]
        new_targets = outputs["one_hot"].to(pred_logits.device)
        text_mask = outputs["text_mask"]

        assert new_targets.dim() == 3
        assert pred_logits.dim() == 3  # batch x from x to

        bs, n, _ = pred_logits.shape
        alpha = self.focal_alpha
        gamma = self.focal_gamma
        logit_scale = outputs.get("doq_logit_scale", None)
        if logit_scale is not None:
            valid_mask = torch.isfinite(pred_logits)
            if text_mask is not None:
                valid_mask = valid_mask & text_mask.unsqueeze(1)
            safe_logits = torch.where(valid_mask, pred_logits, pred_logits.new_zeros(()))
            pred_logits = safe_logits * logit_scale
        if text_mask is not None:
            # ODVG: each sample has different mask
            text_mask = text_mask.repeat(1, pred_logits.size(1)).view(
                outputs["text_mask"].shape[0], -1, outputs["text_mask"].shape[1]
            )
            pred_logits = torch.masked_select(pred_logits, text_mask)
            new_targets = torch.masked_select(new_targets, text_mask)

        new_targets = new_targets.float()
        p = torch.sigmoid(pred_logits)
        ce_loss = F.binary_cross_entropy_with_logits(
            pred_logits, new_targets, reduction="none"
        )
        p_t = p * new_targets + (1 - p) * (1 - new_targets)
        loss = ce_loss * ((1 - p_t) ** gamma)

        if alpha >= 0:
            alpha_t = alpha * new_targets + (1 - alpha) * (1 - new_targets)
            loss = alpha_t * loss

        total_num_pos = 0
        for batch_indices in indices:
            total_num_pos += len(batch_indices[0])
        num_pos_avg_per_gpu = max(total_num_pos, 1.0)
        loss = loss.sum() / num_pos_avg_per_gpu

        losses = {"loss_ce": loss}
        return losses

    def _get_src_permutation_idx(self, indices):
        # permute predictions following indices
        batch_idx = torch.cat(
            [torch.full_like(src, i) for i, (src, _) in enumerate(indices)]
        )
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def _get_tgt_permutation_idx(self, indices):
        # permute targets following indices
        batch_idx = torch.cat(
            [torch.full_like(tgt, i) for i, (_, tgt) in enumerate(indices)]
        )
        tgt_idx = torch.cat([tgt for (_, tgt) in indices])
        return batch_idx, tgt_idx

    def loss_density(self, outputs, targets, indices, num_boxes):
        """Padding-aware MSE between predicted and GT density map.

        Args:
            outputs (_type_): _description_
            targets (_type_): _description_
            indices (_type_): _description_
            num_boxes (_type_): _description_

        """
        if self.weight_dict.get("loss_density_l2", 0.0) == 0:
            return {
                "loss_density_l2": torch.zeros((), device=outputs["density_map"].device)
            }

        density = outputs["density_map"]  # (bs, 1, H/8, W/8)
        bs, _, H_pad, W_pad = density.shape
        gt_densities = []
        valid_mask = torch.zeros(
            (bs, H_pad, W_pad), dtype=torch.bool, device=density.device
        )
        for b, t in enumerate(targets):
            pts = t["boxes"][:, :2]
            H_tgt = min(int(t["size"][0]) // 8, H_pad)
            W_tgt = min(int(t["size"][1]) // 8, W_pad)

            valid_mask[b, :H_tgt, :W_tgt] = True

            per_point = generate_gt_density(
                pts=pts, shape=(H_tgt, W_tgt), s_factor=8.0, normalize=True
            )

            gt_density = per_point.sum(0, keepdim=True)  # [1, H_tgt, W_tgt]

            pad_w = max(0, W_pad - W_tgt)
            pad_h = max(0, H_pad - H_tgt)

            if pad_w > 0 or pad_h > 0:
                gt_density = F.pad(gt_density, (0, pad_w, 0, pad_h))
            gt_densities.append(gt_density[:, :H_pad, :W_pad])

        target_densities = torch.stack(gt_densities, dim=0).to(density.device)

        diff = (density - target_densities) ** 2
        num_valid_pixels = valid_mask.sum().clamp(min=1.0)
        # loss_density = (diff[:, 0] * valid_mask).sum() / bs # / num_valid_pixels
        loss_density = (diff[:, 0] * valid_mask).sum() / num_valid_pixels
        return {"loss_density_l2": loss_density}

    def loss_density_count(self, outputs, targets, indices, num_boxes):
        """Density loss L_D: L1 between predicted density sum and GT density sum."""
        if self.weight_dict.get("loss_density", 0.0) == 0:
            return {
                "loss_density": torch.zeros((), device=outputs["density_map"].device)
            }

        density = outputs["density_map"]  # (bs, 1, H/8, W/8)
        pred_counts = []

        for b, t in enumerate(targets):
            H_tgt = min(int(t["size"][0]) // 8, density.shape[2])
            W_tgt = min(int(t["size"][1]) // 8, density.shape[3])

            pred_counts.append(density[b, 0, :H_tgt, :W_tgt].sum())

        pred_counts = torch.stack(pred_counts)
        gt_counts = torch.tensor(
            [len(t["boxes"]) for t in targets],
            dtype=density.dtype,
            device=density.device,
        )

        loss_density = F.l1_loss(pred_counts, gt_counts)
        return {"loss_density": loss_density}

    def loss_distribution_matching(self, outputs, targets, indices, num_boxes):
        """Compute DM-Count distribution-matching loss.

        Three components (per DM-Count, Wang et al. NeurIPS 2020):
          - count: L1 between predicted density sum and GT count.
          - OT: optimal-transport distance between the per-image normalized
            predicted density and the uniform distribution over GT points,
            computed via Sinkhorn and back-propagated through a surrogate
            linear loss (gradient == OT gradient).
          - TV: total-variation-style L1 between the normalized predicted
            density and the normalized discrete GT density map.

        Adaptations for CountSE (vs. the DM-Count reference):
          - The density map is padded to the batch max; we slice the valid
            region per image using `t["size"]` (consistent with
            `loss_density` / `loss_density_count`).
          - The OT coordinate grid is built per image from `(H_i, W_i)` to
            support variable rectangular maps (see `OT_Loss_Variable`).
          - GT points come from normalized cxcywh `boxes[:, :2]`; we convert
            to original-image pixels via `pts_px = boxes[:, :2] * [W_i, H_i]`.
          - The discrete GT map for the TV term is built at the original
            image resolution then block-sum downsampled by `dm_stride`.

        Args:
            outputs (dict): must contain `density_map` of shape
                `[bs, 1, H_pad/8, W_pad/8]` (softplus, non-negative).
            targets (list[dict]): each dict must contain `boxes` (normalized
                cxcywh) and `size` (tensor `[H_i, W_i]` in pixels).
            indices: unused (kept for signature compatibility with
                `get_loss`).
            num_boxes: unused.

        Returns:
            dict with a single key `"loss_dm"`: the weighted sum of the three
            components. Component weights (`loss_dm.count`, `loss_dm.ot`,
            `loss_dm.tv`) are read from `self.weight_dict` and applied here;
            the outer `loss_dm` weight is applied by the training engine.
        """
        density = outputs["density_map"]  # (bs, 1, H_pad/8, W_pad/8)
        device = density.device
        bs = density.size(0)
        stride = self.dm_stride

        if self.weight_dict.get("loss_dm", 0.0) == 0:
            return {"loss_dm": torch.zeros((), device=device)}

        weight_count = self.weight_dict.get("loss_dm.count", 0.0)
        weight_ot = self.weight_dict.get("loss_dm.ot", 0.0)
        weight_tv = self.weight_dict.get("loss_dm.tv", 0.0)

        # Keep the OT loss internals on the same device as the density map.
        self.ot_loss.device = device

        loss_count = torch.zeros((), device=device)
        loss_ot = torch.zeros((), device=device)
        loss_tv = torch.zeros((), device=device)

        for b, t in enumerate(targets):
            # Original-image size for this sample (post-transform, pre-pad).
            H_i = int(t["size"][0])
            W_i = int(t["size"][1])
            # Density-map spatial size for this sample (clamped to the
            # padded tensor size in case of rounding/edge effects).
            h_i = min(H_i // stride, density.size(2))
            w_i = min(W_i // stride, density.size(3))

            # Slice the valid (un-padded) region of the predicted density.
            density_i = density[b, 0, :h_i, :w_i]  # [h_i, w_i]

            gt_count_i = float(len(t["boxes"]))
            pred_count_i = density_i.sum()

            # --- Count loss: L1 between predicted count and GT count. ---
            loss_count = loss_count + F.l1_loss(
                pred_count_i,
                torch.tensor(gt_count_i, device=device, dtype=density_i.dtype),
                reduction="mean",
            )

            if gt_count_i == 0:
                # OT is undefined for an empty target measure; skip OT and TV
                # for this sample (consistent with DM-Count's `OT_Loss` which
                # skips `if len(im_points) > 0`). The count loss above still
                # penalizes any spurious predicted mass.
                continue

            # --- Per-image normalized predicted density (sums to 1). ---
            density_normed_i = density_i / (pred_count_i + 1e-6)

            # --- GT points in original-image pixel coords. ---
            # `t["boxes"]` are normalized cxcywh; centers are `[:, :2]`.
            pts_px = t["boxes"][:, :2] * torch.tensor(
                [W_i, H_i], dtype=torch.float32, device=device
            )  # [N, 2] in (x, y) pixel coords (always float32)

            # --- OT loss (surrogate). ---
            # OT_Loss_Variable expects batched inputs [1, 1, h, w].
            ot_loss_i, _, _ = self.ot_loss(
                density_normed_i.unsqueeze(0).unsqueeze(0),
                density_i.unsqueeze(0).unsqueeze(0),
                [pts_px],
                H_i,
                W_i,
            )
            loss_ot = loss_ot + ot_loss_i.squeeze()

            # --- TV loss. ---
            # Generate the discrete GT map directly at the density-map stride
            # resolution to avoid huge full-resolution allocations and support
            # arbitrary, non-divisible image dimensions.
            gt_discrete_down = gen_discrete_downsampled(
                h_i, w_i, H_i, W_i, pts_px, stride=stride
            )  # [h_i, w_i]
            gt_discrete_normed = gt_discrete_down / (gt_count_i + 1e-6)
            # DM-Count weights the TV term per-image by the GT count.
            tv_i = self.tv_loss(density_normed_i.float(), gt_discrete_normed).sum() * gt_count_i
            loss_tv = loss_tv + tv_i

        # Average over the batch (matches DM-Count's per-image then mean
        # convention; the engine applies the outer `loss_dm` weight).
        loss_count = loss_count / bs
        loss_ot = loss_ot / bs
        loss_tv = loss_tv / bs

        return {
            "loss_dm": weight_count * loss_count
            + weight_ot * loss_ot
            + weight_tv * loss_tv,
        }

    def loss_generalized(self, outputs, targets, indices, num_boxes):
        """Generalized Loss for Counting and Localization (Wan et al., CVPR 2021)."""
        if self.weight_dict.get("loss_generalized", 0.0) == 0:
            return {
                "loss_generalized": torch.zeros((), device=outputs["density_map"].device)
            }
        gl_res = self.generalized_loss(outputs["density_map"], targets)
        return {
            "loss_generalized": gl_res["loss"],
            "loss_gl_emd": gl_res["emd_loss"],
            "loss_gl_point": gl_res["point_loss"],
            "loss_gl_pixel": gl_res["pixel_loss"],
            "loss_gl_ent": gl_res["entropy"],
        }

    def _release_unused_doq_out(self, outputs):
        """Detach DOQ ranking tensors when the selected loss does not consume them."""
        if (
            self.doq_apply_cls_loss
            and self.doq_cls_loss_type == "logit_scale"
            and outputs.get("interm_outputs", None) is not None
        ):
            return
        doq_out = outputs.get("doq_out", None)
        if doq_out is None:
            return
        if callable(getattr(doq_out, "detach_tensors", None)):
            doq_out.detach_tensors()
        else:
            if isinstance(doq_out, dict):
                for key in list(doq_out.keys()):
                    doq_out[key] = detach_tensor_container(doq_out[key])
            if hasattr(doq_out, "__dict__"):
                for key, val in list(vars(doq_out).items()):
                    setattr(doq_out, key, detach_tensor_container(val))
        outputs["doq_out"] = None

    def _use_doq_localization_consistency(self, outputs, stage: str) -> bool:
        if not self.doq_apply_cls_loss:
            return False
        if self.doq_cls_loss_type != "localization_consistency":
            return False
        if outputs.get("doq_out", None) is None:
            return False
        return stage == "interm" or self.doq_consistency_scope == "all"

    def _prepare_doq_classification(self, outputs):
        """Attach the configured DOQ modifier after intermediate matching."""
        if not self.doq_apply_cls_loss:
            return
        doq_out = outputs.get("doq_out", None)
        interm_outputs = outputs.get("interm_outputs", None)
        if doq_out is None or interm_outputs is None:
            return

        if self.doq_cls_loss_type == "logit_scale":
            selected_m = torch.gather(
                doq_out.ranking_metric, 1, doq_out.selected_indices
            )
            interm_outputs["doq_logit_scale"] = torch.clamp(
                selected_m, min=0.0
            ).unsqueeze(-1)
        elif self._use_doq_localization_consistency(outputs, stage="interm"):
            interm_outputs["doq_localization_consistency"] = True

    def _loss_labels(self, outputs, targets, indices, num_boxes):
        if outputs.get("doq_localization_consistency", False):
            return self.token_sigmoid_localization_consistency_loss(
                outputs, targets, indices, num_boxes
            )
        return self.token_sigmoid_binary_focal_loss(
            outputs, targets, indices, num_boxes
        )

    def _compute_localization_quality(self, src_boxes, target_boxes):
        """Compute detached per-match localization quality scores in [0, 1]."""
        if src_boxes.shape[0] == 0:
            return src_boxes.new_zeros((0,))
        if self.doq_consistency_quality_type == "box_iou":
            ious, _ = box_ops.box_iou(
                box_ops.box_cxcywh_to_xyxy(src_boxes),
                box_ops.box_cxcywh_to_xyxy(target_boxes),
            )
            return torch.diag(ious).clamp(0.0, 1.0).detach()

        center_dist = torch.linalg.norm(
            (src_boxes[:, :2] - target_boxes[:, :2]).float(), dim=-1
        )
        sigma = self.doq_consistency_point_sigma
        if self.doq_consistency_quality_type == "point_exp":
            quality = torch.exp(-center_dist / sigma)
        else:
            quality = torch.exp(-0.5 * (center_dist / sigma) ** 2)
        return quality.clamp(0.0, 1.0).detach()

    def token_sigmoid_localization_consistency_loss(
        self, outputs, targets, indices, num_boxes
    ):
        """Align classification with detached localization quality."""
        pred_logits = outputs["pred_logits"]
        new_targets = outputs["one_hot"].to(
            device=pred_logits.device, dtype=pred_logits.dtype
        )
        text_mask = outputs.get("text_mask", None)
        bs, num_queries, _ = pred_logits.shape

        idx = self._get_src_permutation_idx(indices)
        src_boxes = outputs["pred_boxes"][idx]
        target_boxes = torch.cat(
            [t["boxes"][i] for t, (_, i) in zip(targets, indices)], dim=0
        )
        quality = self._compute_localization_quality(src_boxes, target_boxes)
        target_score_o = new_targets.new_zeros(bs, num_queries, 1)
        target_score_o[idx] = quality.to(pred_logits.dtype).unsqueeze(-1)
        target_score = new_targets * target_score_o

        valid_mask = torch.isfinite(pred_logits)
        if text_mask is not None:
            valid_mask = valid_mask & text_mask.unsqueeze(1)
        safe_logits = torch.where(valid_mask, pred_logits, pred_logits.new_zeros(()))
        pred_score = torch.sigmoid(safe_logits).detach()
        weight = (
            self.doq_consistency_alpha
            * pred_score.pow(self.focal_gamma)
            * (1 - new_targets)
            + target_score
        )
        loss = F.binary_cross_entropy_with_logits(
            safe_logits, target_score, weight=weight, reduction="none"
        )
        loss = torch.where(valid_mask, loss, loss.new_zeros(()))

        total_num_pos = sum(len(batch_indices[0]) for batch_indices in indices)
        loss = loss.sum() / max(total_num_pos, 1.0)
        return {"loss_ce": loss}

    def get_loss(self, loss, outputs, targets, indices, num_boxes, **kwargs):
        loss_map = {
            "labels": self._loss_labels,
            "cardinality": self.loss_cardinality,
            "boxes": self.loss_boxes,
            "density": self.loss_density_count,
            "density_l2": self.loss_density,
            "dm": self.loss_distribution_matching,
            "generalized": self.loss_generalized,
        }
        assert loss in loss_map, f"do you really want to compute {loss} loss?"
        return loss_map[loss](outputs, targets, indices, num_boxes, **kwargs)

    def forward(self, outputs, targets, cat_list, caption, return_indices=False):
        """Compute losses.

        Args:
             outputs: dict of tensors, see the output specification of the
                      model for the format
             targets: list of dicts, such that len(targets) == batch_size.
                      The expected keys in each dict depends on the losses applied, see each loss' doc

             return_indices: used for vis. if True, the layer0-5 indices will be returned as well.

        """
        device = next(iter(outputs.values())).device
        one_hot = torch.zeros(
            outputs["pred_logits"].size(), dtype=torch.int64
        )  # torch.Size([bs, 900, 256])
        token = outputs["token"]

        label_map_list = []
        indices = []
        for j in range(len(cat_list)):  # bs
            label_map = []
            for i in range(len(cat_list[j])):
                label_id = torch.tensor([i])
                per_label = create_positive_map(
                    token[j], label_id, cat_list[j], caption[j], outputs["max_text_len"]
                )
                label_map.append(per_label)
            label_map = torch.stack(label_map, dim=0).squeeze(1)
            label_map_list.append(label_map)
        for j in range(len(cat_list)):  # bs
            for_match = {
                "pred_logits": outputs["pred_logits"][j].unsqueeze(0),
                "pred_boxes": outputs["pred_boxes"][j].unsqueeze(0),
            }
            inds = self.matcher(for_match, [targets[j]], label_map_list[j])
            indices.extend(inds)
        # indices : A list of size batch_size, containing tuples of (index_i, index_j) where:
        # - index_i is the indices of the selected predictions (in order)
        # - index_j is the indices of thek corresponding selected targets (in order)

        # import pdb; pdb.set_trace()
        tgt_ids = [v["labels"].cpu() for v in targets]
        # len(tgt_ids) == bs
        for i in range(len(indices)):
            tgt_ids[i] = tgt_ids[i][indices[i][1]]
            one_hot[i, indices[i][0]] = label_map_list[i][tgt_ids[i]].to(torch.long)
        outputs["one_hot"] = one_hot
        if self._use_doq_localization_consistency(outputs, stage="final"):
            outputs["doq_localization_consistency"] = True
        if return_indices:
            indices0_copy = indices
            indices_list = []

        # Compute the average number of target boxes accross all nodes, for normalization purposes
        num_boxes_list = [len(t["labels"]) for t in targets]
        num_boxes = sum(num_boxes_list)
        num_boxes = torch.as_tensor([num_boxes], dtype=torch.float, device=device)
        if is_dist_avail_and_initialized():
            torch.distributed.all_reduce(num_boxes)
        num_boxes = torch.clamp(num_boxes / get_world_size(), min=1).item()

        # Compute all the requested losses
        losses = {}
        for loss in self.losses:
            losses.update(self.get_loss(loss, outputs, targets, indices, num_boxes))

        # density losses (single map, no aux/interm) — explicit, not in self.losses
        if "density_map" in outputs:
            losses.update(
                self.get_loss("density", outputs, targets, indices, num_boxes)
            )
            losses.update(
                self.get_loss("density_l2", outputs, targets, indices, num_boxes)
            )
            losses.update(self.get_loss("dm", outputs, targets, indices, num_boxes))
            losses.update(
                self.get_loss("generalized", outputs, targets, indices, num_boxes)
            )

        # In case of auxiliary losses, we repeat this process with the output of each intermediate layer.
        if "aux_outputs" in outputs:
            for idx, aux_outputs in enumerate(outputs["aux_outputs"]):
                indices = []
                for j in range(len(cat_list)):  # bs
                    aux_output_single = {
                        "pred_logits": aux_outputs["pred_logits"][j].unsqueeze(0),
                        "pred_boxes": aux_outputs["pred_boxes"][j].unsqueeze(0),
                    }
                    inds = self.matcher(
                        aux_output_single, [targets[j]], label_map_list[j]
                    )
                    indices.extend(inds)
                one_hot_aux = torch.zeros(
                    outputs["pred_logits"].size(), dtype=torch.int64
                )
                tgt_ids = [v["labels"].cpu() for v in targets]
                for i in range(len(indices)):
                    tgt_ids[i] = tgt_ids[i][indices[i][1]]
                    one_hot_aux[i, indices[i][0]] = label_map_list[i][tgt_ids[i]].to(
                        torch.long
                    )
                aux_outputs["one_hot"] = one_hot_aux
                aux_outputs["text_mask"] = outputs["text_mask"]
                if self._use_doq_localization_consistency(outputs, stage="aux"):
                    aux_outputs["doq_localization_consistency"] = True
                if return_indices:
                    indices_list.append(indices)
                for loss in self.losses:
                    kwargs = {}
                    l_dict = self.get_loss(
                        loss, aux_outputs, targets, indices, num_boxes, **kwargs
                    )
                    l_dict = {k + f"_{idx}": v for k, v in l_dict.items()}
                    losses.update(l_dict)

        # interm_outputs loss
        if "interm_outputs" in outputs:
            interm_outputs = outputs["interm_outputs"]
            indices = []
            for j in range(len(cat_list)):  # bs
                interm_output_single = {
                    "pred_logits": interm_outputs["pred_logits"][j].unsqueeze(0),
                    "pred_boxes": interm_outputs["pred_boxes"][j].unsqueeze(0),
                }
                inds = self.matcher(
                    interm_output_single, [targets[j]], label_map_list[j]
                )
                indices.extend(inds)
            one_hot_aux = torch.zeros(outputs["pred_logits"].size(), dtype=torch.int64)
            tgt_ids = [v["labels"].cpu() for v in targets]
            for i in range(len(indices)):
                tgt_ids[i] = tgt_ids[i][indices[i][1]]
                one_hot_aux[i, indices[i][0]] = label_map_list[i][tgt_ids[i]].to(
                    torch.long
                )
            interm_outputs["one_hot"] = one_hot_aux
            interm_outputs["text_mask"] = outputs["text_mask"]
            self._prepare_doq_classification(outputs)
            if return_indices:
                indices_list.append(indices)
            for loss in self.losses:
                kwargs = {}
                l_dict = self.get_loss(
                    loss, interm_outputs, targets, indices, num_boxes, **kwargs
                )
                l_dict = {k + f"_interm": v for k, v in l_dict.items()}
                losses.update(l_dict)

        self._release_unused_doq_out(outputs)

        if return_indices:
            indices_list.append(indices0_copy)
            return losses, indices_list

        return losses


class PostProcess(nn.Module):
    """This module converts the model's output into the format expected by the coco api"""

    def __init__(
        self,
        num_select=100,
        text_encoder_type="text_encoder_type",
        nms_iou_threshold=-1,
        use_coco_eval=False,
        args=None,
    ) -> None:
        super().__init__()
        self.num_select = num_select
        self.tokenizer = get_tokenlizer.get_tokenlizer(text_encoder_type)
        if args.use_coco_eval:
            from pycocotools.coco import COCO

            coco = COCO(args.coco_val_path)
            category_dict = coco.loadCats(coco.getCatIds())
            cat_list = [item["name"] for item in category_dict]
        else:
            cat_list = args.label_list
        caption = " . ".join(cat_list) + " ."
        tokenized = self.tokenizer(caption, padding="longest", return_tensors="pt")
        label_list = torch.arange(len(cat_list))
        pos_map = create_positive_map(tokenized, label_list, cat_list, caption)
        # build a mapping from label_id to pos_map

        self.nms_iou_threshold = nms_iou_threshold
        self.positive_map = pos_map

    @torch.no_grad()
    def forward(self, outputs, target_sizes, not_to_xyxy=False, test=False):
        """Perform the computation
        Parameters:
            outputs: raw outputs of the model
            target_sizes: tensor of dimension [batch_size x 2] containing the size of each images of the batch
                          For evaluation, this must be the original image size (before any data augmentation)
                          For visualization, this should be the image size after data augment, but before padding
        """
        num_select = self.num_select
        out_logits, out_bbox = outputs["pred_logits"], outputs["pred_boxes"]

        prob_to_token = out_logits.sigmoid()
        pos_maps = self.positive_map.to(prob_to_token.device)
        for label_ind in range(len(pos_maps)):
            if pos_maps[label_ind].sum() != 0:
                pos_maps[label_ind] = pos_maps[label_ind] / pos_maps[label_ind].sum()

        prob_to_label = prob_to_token @ pos_maps.T

        assert len(out_logits) == len(target_sizes)
        assert target_sizes.shape[1] == 2

        prob = prob_to_label
        topk_values, topk_indexes = torch.topk(
            prob.view(prob.shape[0], -1), num_select, dim=1
        )
        scores = topk_values
        topk_boxes = torch.div(topk_indexes, prob.shape[2], rounding_mode="trunc")
        labels = topk_indexes % prob.shape[2]
        if not_to_xyxy:
            boxes = out_bbox
        else:
            boxes = box_ops.box_cxcywh_to_xyxy(out_bbox)

        # if test:
        #     assert not not_to_xyxy
        #     boxes[:,:,2:] = boxes[:,:,2:] - boxes[:,:,:2]
        boxes = torch.gather(boxes, 1, topk_boxes.unsqueeze(-1).repeat(1, 1, 4))

        # and from relative [0, 1] to absolute [0, height] coordinates
        img_h, img_w = target_sizes.unbind(1)
        scale_fct = torch.stack([img_w, img_h, img_w, img_h], dim=1)
        boxes = boxes * scale_fct[:, None, :]

        if self.nms_iou_threshold > 0:
            item_indices = [
                nms(b, s, iou_threshold=self.nms_iou_threshold)
                for b, s in zip(boxes, scores)
            ]

            results = [
                {"scores": s[i], "labels": l[i], "boxes": b[i]}
                for s, l, b, i in zip(scores, labels, boxes, item_indices)
            ]
        else:
            results = [
                {"scores": s, "labels": l, "boxes": b}
                for s, l, b in zip(scores, labels, boxes)
            ]
        results = [
            {"scores": s, "labels": l, "boxes": b}
            for s, l, b in zip(scores, labels, boxes)
        ]
        return results


@MODULE_BUILD_FUNCS.registe_with_name(module_name="groundingdino")
def build_groundingdino(args):
    device = torch.device(args.device)
    backbone = build_backbone(args)
    transformer = build_transformer(args)

    dn_labelbook_size = args.dn_labelbook_size
    dec_pred_bbox_embed_share = args.dec_pred_bbox_embed_share
    sub_sentence_present = args.sub_sentence_present

    model = GroundingDINO(
        backbone,
        transformer,
        num_queries=args.num_queries,
        aux_loss=args.aux_loss,
        iter_update=True,
        query_dim=4,
        num_feature_levels=args.num_feature_levels,
        nheads=args.nheads,
        dec_pred_bbox_embed_share=dec_pred_bbox_embed_share,
        two_stage_type=args.two_stage_type,
        two_stage_bbox_embed_share=args.two_stage_bbox_embed_share,
        two_stage_class_embed_share=args.two_stage_class_embed_share,
        num_patterns=args.num_patterns,
        dn_number=0,
        dn_box_noise_scale=args.dn_box_noise_scale,
        dn_label_noise_ratio=args.dn_label_noise_ratio,
        dn_labelbook_size=dn_labelbook_size,
        text_encoder_type=args.text_encoder_type,
        sub_sentence_present=sub_sentence_present,
        max_text_len=args.max_text_len,
    )

    matcher = build_matcher(args)

    # prepare weight dict
    weight_dict = {"loss_ce": args.cls_loss_coef, "loss_bbox": args.bbox_loss_coef}
    weight_dict["loss_giou"] = args.giou_loss_coef
    clean_weight_dict_wo_dn = copy.deepcopy(weight_dict)

    clean_weight_dict = copy.deepcopy(weight_dict)

    # TODO this is a hack
    if args.aux_loss:
        aux_weight_dict = {}
        for i in range(args.dec_layers - 1):
            aux_weight_dict.update(
                {k + f"_{i}": v for k, v in clean_weight_dict.items()}
            )
        weight_dict.update(aux_weight_dict)

    if args.two_stage_type != "no":
        interm_weight_dict = {}
        try:
            no_interm_box_loss = args.no_interm_box_loss
        except:
            no_interm_box_loss = False
        _coeff_weight_dict = {
            "loss_ce": 1.0,
            "loss_bbox": 1.0 if not no_interm_box_loss else 0.0,
            "loss_giou": 1.0 if not no_interm_box_loss else 0.0,
        }
        try:
            interm_loss_coef = args.interm_loss_coef
        except:
            interm_loss_coef = 1.0
        interm_weight_dict.update(
            {
                k + f"_interm": v * interm_loss_coef * _coeff_weight_dict[k]
                for k, v in clean_weight_dict_wo_dn.items()
            }
        )
        weight_dict.update(interm_weight_dict)

    # density loss weight (single term; added after aux/interm so it is not
    # expanded into aux/interm variants or the _coeff_weight_dict lookup).
    weight_dict["loss_density"] = getattr(args, "density_loss_coef", 0.0)
    weight_dict["loss_density_l2"] = getattr(args, "density_l2_coeff", 0.0)
    weight_dict["loss_dm"] = getattr(args, "density_dm_loss_coef", 0.0)
    weight_dict["loss_dm.count"] = getattr(args, "density_dm_loss_count_coef", 0.0)
    weight_dict["loss_dm.ot"] = getattr(args, "density_dm_loss_ot_coef", 0.0)
    weight_dict["loss_dm.tv"] = getattr(args, "density_dm_loss_tv_coef", 0.0)
    weight_dict["loss_generalized"] = getattr(args, "density_gl_loss_coef", 0.0)

    # losses = ['labels', 'boxes', 'cardinality']
    losses = ["labels", "boxes"]

    criterion = SetCriterion(
        matcher=matcher,
        weight_dict=weight_dict,
        focal_alpha=args.focal_alpha,
        focal_gamma=args.focal_gamma,
        losses=losses,
        dm_ot_reg=getattr(args, "density_dm_loss_sinkhorn_reg", 10.0),
        dm_ot_iter=getattr(args, "density_dm_loss_sinkhorn_iter", 100),
        dm_stride=8,
        dm_norm_cood=getattr(args, "density_dm_loss_norm_cood", False),
        dm_device=device,
        gl_tau=getattr(args, "density_gl_tau", 0.1),
        gl_blur=getattr(args, "density_gl_blur", 0.01),
        gl_reach=getattr(args, "density_gl_reach", 0.5),
        gl_scaling=getattr(args, "density_gl_scaling", 0.5),
        gl_p=getattr(args, "density_gl_p", 1.0),
        gl_cost=getattr(args, "density_gl_cost", "per"),
        gl_d_point=getattr(args, "density_gl_d_point", "l1"),
        gl_d_pixel=getattr(args, "density_gl_d_pixel", "l2"),
        gl_norm_mode=getattr(args, "density_gl_norm_mode", "unit"),
        doq_cls_loss_type=getattr(args, "doq_cls_loss_type", "logit_scale"),
        doq_consistency_alpha=getattr(args, "doq_consistency_alpha", 0.75),
        doq_apply_cls_loss=getattr(args, "doq_apply_cls_loss", True),
        doq_consistency_scope=getattr(args, "doq_consistency_scope", "interm"),
        doq_consistency_quality_type=getattr(
            args, "doq_consistency_quality_type", "box_iou"
        ),
        doq_consistency_point_sigma=getattr(
            args, "doq_consistency_point_sigma", 0.1
        ),
    )
    criterion.to(device)
    postprocessors = {
        "bbox": PostProcess(
            num_select=args.num_select,
            text_encoder_type=args.text_encoder_type,
            nms_iou_threshold=args.nms_iou_threshold,
            args=args,
        )
    }

    return model, criterion, postprocessors


def create_positive_map(
    tokenized, tokens_positive, cat_list, caption, max_text_len=256
):
    """construct a map such that positive_map[i,j] = True iff box i is associated to token j"""
    positive_map = torch.zeros((len(tokens_positive), max_text_len), dtype=torch.float)

    for j, label in enumerate(tokens_positive):
        start_ind = caption.find(cat_list[label])
        end_ind = start_ind + len(cat_list[label]) - 1
        beg_pos = tokenized.char_to_token(start_ind)
        try:
            end_pos = tokenized.char_to_token(end_ind)
        except:
            end_pos = None
        if end_pos is None:
            try:
                end_pos = tokenized.char_to_token(end_ind - 1)
                if end_pos is None:
                    end_pos = tokenized.char_to_token(end_ind - 2)
            except:
                end_pos = None
        # except Exception as e:
        #     print("beg:", beg, "end:", end)
        #     print("token_positive:", tokens_positive)
        #     # print("beg_pos:", beg_pos, "end_pos:", end_pos)
        #     raise e
        # if beg_pos is None:
        #     try:
        #         beg_pos = tokenized.char_to_token(beg + 1)
        #         if beg_pos is None:
        #             beg_pos = tokenized.char_to_token(beg + 2)
        #     except:
        #         beg_pos = None
        # if end_pos is None:
        #     try:
        #         end_pos = tokenized.char_to_token(end - 2)
        #         if end_pos is None:
        #             end_pos = tokenized.char_to_token(end - 3)
        #     except:
        #         end_pos = None
        if beg_pos is None or end_pos is None:
            continue
        if beg_pos < 0 or end_pos < 0:
            continue
        if beg_pos > end_pos:
            continue
        # assert beg_pos is not None and end_pos is not None
        positive_map[j, beg_pos : end_pos + 1].fill_(1)
    return positive_map
