import copy
import math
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


def _build_criterion(
    loss_type,
    *,
    apply_cls_loss=True,
    consistency_scope="interm",
    consistency_quality_type="box_iou",
    consistency_point_sigma=0.1,
):
    matcher = HungarianMatcher(cost_class=1.0, cost_bbox=1.0, cost_giou=0.0)
    return SetCriterion(
        matcher=matcher,
        weight_dict={
            "loss_ce": 1.0,
            "loss_bbox": 1.0,
            "loss_giou": 0.0,
            "loss_ce_0": 1.0,
            "loss_bbox_0": 1.0,
            "loss_giou_0": 0.0,
            "loss_ce_interm": 1.0,
            "loss_bbox_interm": 1.0,
            "loss_giou_interm": 0.0,
        },
        focal_alpha=0.25,
        focal_gamma=2.0,
        losses=["labels", "boxes"],
        doq_cls_loss_type=loss_type,
        doq_apply_cls_loss=apply_cls_loss,
        doq_consistency_scope=consistency_scope,
        doq_consistency_quality_type=consistency_quality_type,
        doq_consistency_point_sigma=consistency_point_sigma,
    )


def _make_outputs(*, include_doq=True, requires_grad=True, include_aux=False):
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
    if include_aux:
        aux_logits = torch.randn(bs, nq, text_len, requires_grad=requires_grad)
        aux_boxes = torch.rand(bs, nq, 4, requires_grad=requires_grad).clamp(0.05, 0.95)
        outputs["aux_outputs"] = [
            {
                "pred_logits": aux_logits.masked_fill(
                    ~text_mask.unsqueeze(1), float("-inf")
                ),
                "pred_boxes": aux_boxes,
            }
        ]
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

    def test_disabled_apply_cls_loss_releases_doq_out_for_both_variants(self):
        for loss_type in ("logit_scale", "localization_consistency"):
            with self.subTest(loss_type=loss_type):
                criterion = _build_criterion(loss_type, apply_cls_loss=False)
                outputs, targets, ranking_src = _make_outputs()
                retained_doq = outputs["doq_out"]

                losses = criterion(outputs, targets, [["cat"]], ["cat"])

                self.assertIsNone(outputs["doq_out"])
                self.assertIsNone(retained_doq.ranking_metric.grad_fn)
                self.assertFalse(retained_doq.ranking_metric.requires_grad)

                total_loss = sum(
                    losses[key] * criterion.weight_dict[key]
                    for key in losses
                    if key in criterion.weight_dict
                )
                total_loss.backward()
                self.assertIsNone(ranking_src.grad)

    def test_logit_scale_without_interm_outputs_releases_doq_out(self):
        criterion = _build_criterion("logit_scale", apply_cls_loss=True)
        outputs, targets, ranking_src = _make_outputs()
        del outputs["interm_outputs"]
        retained_doq = outputs["doq_out"]

        losses = criterion(outputs, targets, [["cat"]], ["cat"])

        self.assertIsNone(outputs["doq_out"])
        self.assertIsNone(retained_doq.ranking_metric.grad_fn)
        self.assertFalse(retained_doq.ranking_metric.requires_grad)
        losses["loss_ce"].backward()
        self.assertIsNone(ranking_src.grad)

    def test_point_quality_metrics_match_analytical_reference_and_detach_boxes(self):
        sigma = 0.1
        pred_boxes_src = torch.tensor([[[0.53, 0.46, 0.08, 0.08]]], requires_grad=True)
        target_box = torch.tensor([[0.50, 0.50, 0.002, 0.002]])
        center_dist = math.hypot(0.53 - 0.50, 0.46 - 0.50)

        for quality_type, expected_q in (
            ("point_exp", math.exp(-center_dist / sigma)),
            ("point_gaussian", math.exp(-0.5 * (center_dist / sigma) ** 2)),
        ):
            with self.subTest(quality_type=quality_type):
                criterion = _build_criterion(
                    "localization_consistency",
                    consistency_quality_type=quality_type,
                    consistency_point_sigma=sigma,
                )
                raw_logits = torch.tensor([[[1.5, -0.5, -2.0]]], requires_grad=True)
                text_mask = torch.tensor([[True, True, False]])
                pred_logits = raw_logits.masked_fill(~text_mask.unsqueeze(1), float("-inf"))
                pred_boxes = pred_boxes_src.clone()
                outputs = {
                    "pred_logits": pred_logits,
                    "pred_boxes": pred_boxes,
                    "one_hot": torch.tensor([[[1, 0, 0]]]),
                    "text_mask": text_mask,
                    "doq_localization_consistency": True,
                }
                targets = [{"boxes": target_box}]
                indices = [(torch.tensor([0]), torch.tensor([0]))]

                loss = criterion.get_loss("labels", outputs, targets, indices, 1.0)[
                    "loss_ce"
                ]

                target_score = torch.tensor([[[expected_q, 0.0, 0.0]]])
                binary_target = torch.tensor([[[1.0, 0.0, 0.0]]])
                safe_logits = torch.where(
                    text_mask.unsqueeze(1), raw_logits.detach(), torch.zeros(())
                )
                pred_score = safe_logits.sigmoid()
                weight = (
                    0.75 * pred_score.pow(2.0) * (1 - binary_target) + target_score
                )
                bce = F.binary_cross_entropy_with_logits(
                    safe_logits, target_score, weight=weight, reduction="none"
                )
                expected = (bce * text_mask.unsqueeze(1).float()).sum()

                self.assertTrue(
                    torch.allclose(loss, expected, rtol=1e-5, atol=1e-5),
                    f"loss={loss.item()}, expected={expected.item()}",
                )

                loss.backward()
                self.assertIsNone(pred_boxes_src.grad)
                self.assertIsNotNone(raw_logits.grad)
                self.assertTrue(torch.isfinite(raw_logits.grad).all())
                self.assertEqual(raw_logits.grad[0, 0, 2].item(), 0.0)

    def test_animal39_2px_point_box_avoids_box_iou_degeneracy(self):
        gt_box = torch.tensor([[0.50, 0.50, 2.0 / 1000.0, 2.0 / 1000.0]])
        pred_box = torch.tensor([[[0.52, 0.50, 0.06, 0.06]]])
        targets = [{"boxes": gt_box}]
        indices = [(torch.tensor([0]), torch.tensor([0]))]

        results = {}
        for quality_type in ("box_iou", "point_exp", "point_gaussian"):
            criterion = _build_criterion(
                "localization_consistency",
                consistency_quality_type=quality_type,
                consistency_point_sigma=0.1,
            )
            quality = criterion._compute_localization_quality(pred_box[0], gt_box)
            pred_logits = torch.tensor([[[-1.0, -1.0]]], requires_grad=True)
            outputs = {
                "pred_logits": pred_logits,
                "pred_boxes": pred_box,
                "one_hot": torch.tensor([[[1, 0]]]),
                "text_mask": torch.ones(1, 2, dtype=torch.bool),
                "doq_localization_consistency": True,
            }
            loss = criterion.get_loss("labels", outputs, targets, indices, 1.0)[
                "loss_ce"
            ]
            loss.backward()
            results[quality_type] = (
                quality.item(),
                abs(pred_logits.grad[0, 0, 0].item()),
            )

        self.assertLess(results["box_iou"][0], 0.005)
        self.assertLess(results["box_iou"][1], 0.005)
        for point_type in ("point_exp", "point_gaussian"):
            self.assertGreater(results[point_type][0], 0.7)
            self.assertGreater(results[point_type][1], 0.3)

    def test_empty_targets_for_all_quality_metrics_are_finite(self):
        for quality_type in ("box_iou", "point_exp", "point_gaussian"):
            with self.subTest(quality_type=quality_type):
                criterion = _build_criterion(
                    "localization_consistency",
                    consistency_quality_type=quality_type,
                )
                pred_logits = torch.tensor([[[0.4, -0.8]]], requires_grad=True)
                outputs = {
                    "pred_logits": pred_logits,
                    "pred_boxes": torch.tensor([[[0.5, 0.5, 0.1, 0.1]]]),
                    "one_hot": torch.zeros(1, 1, 2, dtype=torch.int64),
                    "text_mask": torch.ones(1, 2, dtype=torch.bool),
                    "doq_localization_consistency": True,
                }
                targets = [{"boxes": torch.zeros((0, 4))}]
                indices = [
                    (
                        torch.zeros((0,), dtype=torch.long),
                        torch.zeros((0,), dtype=torch.long),
                    )
                ]

                loss = criterion.get_loss("labels", outputs, targets, indices, 1.0)[
                    "loss_ce"
                ]
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                self.assertIsNotNone(pred_logits.grad)
                self.assertTrue(torch.isfinite(pred_logits.grad).all())

    def test_consistency_scope_all_vs_interm_with_aux_outputs(self):
        base_outputs, targets, _ = _make_outputs(include_doq=False, include_aux=True)
        base_criterion = _build_criterion(
            "localization_consistency",
            consistency_scope="interm",
            consistency_quality_type="point_exp",
        )
        base_losses = base_criterion(base_outputs, targets, [["cat"]], ["cat"])

        interm_outputs, _, _ = _make_outputs(include_doq=True, include_aux=True)
        interm_criterion = _build_criterion(
            "localization_consistency",
            consistency_scope="interm",
            consistency_quality_type="point_exp",
        )
        interm_losses = interm_criterion(interm_outputs, targets, [["cat"]], ["cat"])

        self.assertTrue(torch.equal(interm_losses["loss_ce"], base_losses["loss_ce"]))
        self.assertTrue(
            torch.equal(interm_losses["loss_ce_0"], base_losses["loss_ce_0"])
        )
        self.assertFalse(
            torch.equal(interm_losses["loss_ce_interm"], base_losses["loss_ce_interm"])
        )

        all_outputs, _, ranking_src = _make_outputs(include_doq=True, include_aux=True)
        raw_logits = [
            all_outputs["pred_logits"].detach().clone(),
            all_outputs["aux_outputs"][0]["pred_logits"].detach().clone(),
            all_outputs["interm_outputs"]["pred_logits"].detach().clone(),
        ]
        tracked_boxes = [
            all_outputs["pred_boxes"],
            all_outputs["aux_outputs"][0]["pred_boxes"],
            all_outputs["interm_outputs"]["pred_boxes"],
        ]
        for box_tensor in tracked_boxes:
            box_tensor.retain_grad()

        all_criterion = _build_criterion(
            "localization_consistency",
            consistency_scope="all",
            consistency_quality_type="point_exp",
        )
        with patch.object(
            all_criterion.matcher, "forward", wraps=all_criterion.matcher.forward
        ) as matcher_forward:
            all_losses = all_criterion(all_outputs, targets, [["cat"]], ["cat"])

        self.assertIsNone(all_outputs["doq_out"])
        matched_logits = [
            call.args[0]["pred_logits"] for call in matcher_forward.call_args_list
        ]
        self.assertEqual(len(matched_logits), 3)
        for observed, expected_raw in zip(matched_logits, raw_logits):
            self.assertTrue(torch.equal(observed, expected_raw))

        for ce_key in ("loss_ce", "loss_ce_0", "loss_ce_interm"):
            self.assertFalse(torch.equal(all_losses[ce_key], base_losses[ce_key]), ce_key)
        self.assertTrue(
            torch.equal(all_losses["loss_ce_interm"], interm_losses["loss_ce_interm"])
        )
        for box_key in (
            "loss_bbox",
            "loss_giou",
            "loss_bbox_0",
            "loss_giou_0",
            "loss_bbox_interm",
            "loss_giou_interm",
        ):
            self.assertTrue(torch.equal(all_losses[box_key], base_losses[box_key]), box_key)

        cls_total = (
            all_losses["loss_ce"] + all_losses["loss_ce_0"] + all_losses["loss_ce_interm"]
        )
        cls_total.backward()
        self.assertIsNone(ranking_src.grad)
        for box_tensor in tracked_boxes:
            self.assertIsNone(box_tensor.grad)

    def test_consistency_scope_all_preserves_doq_off_parity(self):
        off_outputs, targets, _ = _make_outputs(include_doq=False, include_aux=True)
        off_tracked = [
            off_outputs["pred_logits"],
            off_outputs["pred_boxes"],
            off_outputs["aux_outputs"][0]["pred_logits"],
            off_outputs["aux_outputs"][0]["pred_boxes"],
            off_outputs["interm_outputs"]["pred_logits"],
            off_outputs["interm_outputs"]["pred_boxes"],
        ]
        for tensor in off_tracked:
            tensor.retain_grad()
        off_criterion = _build_criterion(
            "logit_scale",
            consistency_scope="interm",
            consistency_quality_type="box_iou",
        )
        off_losses = off_criterion(off_outputs, targets, [["cat"]], ["cat"])
        sum(
            off_losses[k] * off_criterion.weight_dict[k]
            for k in off_losses
            if k in off_criterion.weight_dict
        ).backward()
        off_grads = [t.grad.detach().clone() for t in off_tracked]

        all_outputs, targets, _ = _make_outputs(include_doq=False, include_aux=True)
        all_tracked = [
            all_outputs["pred_logits"],
            all_outputs["pred_boxes"],
            all_outputs["aux_outputs"][0]["pred_logits"],
            all_outputs["aux_outputs"][0]["pred_boxes"],
            all_outputs["interm_outputs"]["pred_logits"],
            all_outputs["interm_outputs"]["pred_boxes"],
        ]
        for tensor in all_tracked:
            tensor.retain_grad()
        all_criterion = _build_criterion(
            "localization_consistency",
            consistency_scope="all",
            consistency_quality_type="point_exp",
        )
        all_losses = all_criterion(all_outputs, targets, [["cat"]], ["cat"])
        sum(
            all_losses[k] * all_criterion.weight_dict[k]
            for k in all_losses
            if k in all_criterion.weight_dict
        ).backward()
        all_grads = [t.grad.detach().clone() for t in all_tracked]

        self.assertEqual(off_losses.keys(), all_losses.keys())
        for key in off_losses:
            self.assertTrue(torch.equal(off_losses[key], all_losses[key]), key)
        for idx, (g0, g1) in enumerate(zip(off_grads, all_grads)):
            self.assertTrue(torch.equal(g0, g1), f"gradient {idx}")

    def test_consistency_scope_all_respects_disabled_apply_cls_loss(self):
        off_outputs, targets, _ = _make_outputs(include_doq=False, include_aux=True)
        off_criterion = _build_criterion("localization_consistency")
        off_losses = off_criterion(off_outputs, targets, [["cat"]], ["cat"])

        gated_outputs, targets, ranking_src = _make_outputs(
            include_doq=True, include_aux=True
        )
        gated_criterion = _build_criterion(
            "localization_consistency",
            apply_cls_loss=False,
            consistency_scope="all",
            consistency_quality_type="point_exp",
        )
        gated_losses = gated_criterion(gated_outputs, targets, [["cat"]], ["cat"])

        self.assertIsNone(gated_outputs["doq_out"])
        self.assertEqual(off_losses.keys(), gated_losses.keys())
        for key in off_losses:
            self.assertTrue(torch.equal(off_losses[key], gated_losses[key]), key)

        sum(
            gated_losses[k] * gated_criterion.weight_dict[k]
            for k in gated_losses
            if k in gated_criterion.weight_dict
        ).backward()
        self.assertIsNone(ranking_src.grad)

    def test_set_criterion_rejects_invalid_consistency_parameters(self):
        with self.assertRaisesRegex(ValueError, "scope"):
            _build_criterion("localization_consistency", consistency_scope="decoder")
        with self.assertRaisesRegex(ValueError, "quality"):
            _build_criterion(
                "localization_consistency", consistency_quality_type="unknown"
            )
        for bad_sigma in (0.0, -0.5, float("nan"), float("inf")):
            with self.subTest(bad_sigma=bad_sigma):
                with self.assertRaisesRegex(ValueError, "doq_consistency_point_sigma"):
                    _build_criterion(
                        "localization_consistency", consistency_point_sigma=bad_sigma
                    )


if __name__ == "__main__":
    unittest.main()
