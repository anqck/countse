import copy
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from models.GroundingDINO.doq import DOQOutput
from models.GroundingDINO.groundingdino import SetCriterion
from models.GroundingDINO.matcher import HungarianMatcher


class _MockTokenized:
    def char_to_token(self, idx):
        return 1


def _build_criterion(loss_type):
    matcher = HungarianMatcher(cost_class=1.0, cost_bbox=1.0, cost_giou=0.0)
    return SetCriterion(
        matcher=matcher,
        weight_dict={
            "loss_ce": 1.0,
            "loss_bbox": 1.0,
            "loss_giou": 0.0,
            "loss_ce_interm": 1.0,
            "loss_bbox_interm": 1.0,
            "loss_giou_interm": 0.0,
        },
        focal_alpha=0.25,
        focal_gamma=2.0,
        losses=["labels", "boxes"],
        doq_cls_loss_type=loss_type,
    )


def _make_outputs(*, include_doq=True, requires_grad=True):
    torch.manual_seed(7)
    bs, nq, text_len, total_tokens = 1, 3, 4, 5
    text_mask = torch.tensor([[True, True, True, False]])
    final_logits = torch.randn(bs, nq, text_len, requires_grad=requires_grad)
    interm_logits = torch.randn(bs, nq, text_len, requires_grad=requires_grad)
    final_boxes = torch.rand(bs, nq, 4, requires_grad=requires_grad).clamp(0.05, 0.95)
    interm_boxes = torch.rand(bs, nq, 4, requires_grad=requires_grad).clamp(0.05, 0.95)
    ranking_src = torch.rand(bs, total_tokens, requires_grad=requires_grad)
    outputs = {
        "pred_logits": final_logits.masked_fill(~text_mask.unsqueeze(1), float("-inf")),
        "pred_boxes": final_boxes,
        "token": [_MockTokenized()],
        "max_text_len": text_len,
        "text_mask": text_mask,
        "interm_outputs": {
            "pred_logits": interm_logits.masked_fill(
                ~text_mask.unsqueeze(1), float("-inf")
            ),
            "pred_boxes": interm_boxes,
        },
    }
    if include_doq:
        outputs["doq_out"] = DOQOutput(
            ranking_metric=ranking_src + 0.1,
            selected_indices=torch.tensor([[0, 2, 4]], dtype=torch.long),
        )
    targets = [
        {
            "labels": torch.tensor([0]),
            "boxes": torch.tensor([[0.4, 0.4, 0.2, 0.2]]),
        }
    ]
    return outputs, targets, ranking_src


class TestDOQClassificationVariants(unittest.TestCase):
    def test_logit_scale_uses_one_interm_loss_and_raw_matching_logits(self):
        criterion = _build_criterion("logit_scale")
        outputs, targets, ranking_src = _make_outputs()
        raw_interm = outputs["interm_outputs"]["pred_logits"].detach().clone()

        with patch.object(
            criterion.matcher, "forward", wraps=criterion.matcher.forward
        ) as matcher_forward:
            losses = criterion(outputs, targets, [["cat"]], ["cat"])

        self.assertNotIn("loss_doq", losses)
        self.assertIn("loss_ce_interm", losses)
        matched_logits = matcher_forward.call_args_list[-1].args[0]["pred_logits"]
        self.assertTrue(torch.equal(matched_logits, raw_interm))
        losses["loss_ce_interm"].backward()
        self.assertIsNotNone(ranking_src.grad)
        self.assertTrue(torch.isfinite(ranking_src.grad).all())

    def test_localization_consistency_detaches_iou_and_doq_ranking(self):
        criterion = _build_criterion("localization_consistency")
        outputs, targets, ranking_src = _make_outputs()
        interm_boxes = outputs["interm_outputs"]["pred_boxes"]
        interm_boxes.retain_grad()

        losses = criterion(outputs, targets, [["cat"]], ["cat"])

        self.assertNotIn("loss_doq", losses)
        self.assertIsNone(outputs["doq_out"])
        losses["loss_ce_interm"].backward()
        self.assertIsNone(interm_boxes.grad)
        self.assertIsNone(ranking_src.grad)

    def test_localization_consistency_matches_perfect_iou_reference(self):
        criterion = _build_criterion("localization_consistency")
        pred_logits = torch.tensor([[[2.0, -1.0]]], requires_grad=True)
        pred_boxes = torch.tensor([[[0.5, 0.5, 0.2, 0.2]]])
        outputs = {
            "pred_logits": pred_logits,
            "pred_boxes": pred_boxes,
            "one_hot": torch.tensor([[[1, 0]]]),
            "text_mask": torch.ones(1, 2, dtype=torch.bool),
            "doq_localization_consistency": True,
        }
        targets = [{"boxes": torch.tensor([[0.5, 0.5, 0.2, 0.2]])}]
        indices = [(torch.tensor([0]), torch.tensor([0]))]

        loss = criterion.get_loss("labels", outputs, targets, indices, 1.0)["loss_ce"]

        target_score = torch.tensor([[[1.0, 0.0]]])
        binary_target = torch.tensor([[[1.0, 0.0]]])
        pred_score = pred_logits.sigmoid().detach()
        weight = 0.75 * pred_score.pow(2.0) * (1 - binary_target) + target_score
        expected = F.binary_cross_entropy_with_logits(
            pred_logits, target_score, weight=weight, reduction="none"
        ).sum()
        self.assertTrue(
            torch.allclose(loss, expected, rtol=1e-4, atol=1e-4),
            f"loss={loss.item()}, expected={expected.item()}",
        )

    def test_doq_on_only_changes_encoder_classification(self):
        losses_by_variant = {}
        for loss_type in ("logit_scale", "localization_consistency"):
            outputs, targets, _ = _make_outputs()
            criterion = _build_criterion(loss_type)
            losses_by_variant[loss_type] = criterion(
                outputs, targets, [["cat"]], ["cat"]
            )

        first = losses_by_variant["logit_scale"]
        second = losses_by_variant["localization_consistency"]
        self.assertEqual(first.keys(), second.keys())
        for key in (
            "loss_ce",
            "loss_bbox",
            "loss_giou",
            "loss_bbox_interm",
            "loss_giou_interm",
        ):
            self.assertTrue(torch.equal(first[key], second[key]), key)
        self.assertFalse(
            torch.equal(first["loss_ce_interm"], second["loss_ce_interm"])
        )

    def test_doq_off_losses_are_exactly_equal_across_variants(self):
        outputs, targets, _ = _make_outputs(include_doq=False, requires_grad=False)
        losses_by_variant = {}
        for loss_type in ("logit_scale", "localization_consistency"):
            criterion = _build_criterion(loss_type)
            losses_by_variant[loss_type] = criterion(
                copy.deepcopy(outputs), targets, [["cat"]], ["cat"]
            )

        first = losses_by_variant["logit_scale"]
        second = losses_by_variant["localization_consistency"]
        self.assertEqual(first.keys(), second.keys())
        self.assertNotIn("loss_doq", first)
        for key in first:
            self.assertTrue(torch.equal(first[key], second[key]), key)

    def test_doq_off_gradients_are_exactly_equal_across_variants(self):
        gradients = {}
        for loss_type in ("logit_scale", "localization_consistency"):
            outputs, targets, _ = _make_outputs(include_doq=False)
            tracked = [
                outputs["pred_logits"],
                outputs["pred_boxes"],
                outputs["interm_outputs"]["pred_logits"],
                outputs["interm_outputs"]["pred_boxes"],
            ]
            for tensor in tracked:
                tensor.retain_grad()
            criterion = _build_criterion(loss_type)
            losses = criterion(outputs, targets, [["cat"]], ["cat"])
            total_loss = sum(
                losses[key] * criterion.weight_dict[key]
                for key in losses
                if key in criterion.weight_dict
            )
            total_loss.backward()
            gradients[loss_type] = [tensor.grad.detach().clone() for tensor in tracked]

        for index, (first, second) in enumerate(
            zip(
                gradients["logit_scale"],
                gradients["localization_consistency"],
            )
        ):
            self.assertIsNotNone(first)
            self.assertIsNotNone(second)
            self.assertTrue(torch.equal(first, second), f"gradient {index}")


if __name__ == "__main__":
    unittest.main()
