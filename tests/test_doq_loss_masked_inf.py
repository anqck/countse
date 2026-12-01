import unittest

import torch

from models.GroundingDINO.doq import DOQOutput
from models.GroundingDINO.groundingdino import SetCriterion
from models.GroundingDINO.matcher import HungarianMatcher


class _MockTokenized:
    def char_to_token(self, idx):
        return 1


def _build_doq_criterion(doq_weight: float = 1.0) -> SetCriterion:
    matcher = HungarianMatcher(cost_class=1.0, cost_bbox=1.0, cost_giou=0.0)
    weight_dict = {
        "loss_ce": 1.0,
        "loss_bbox": 1.0,
        "loss_giou": 0.0,
        "loss_ce_interm": 1.0,
        "loss_bbox_interm": 1.0,
        "loss_giou_interm": 0.0,
    }
    return SetCriterion(
        matcher=matcher,
        weight_dict=weight_dict,
        focal_alpha=0.25,
        focal_gamma=2.0,
        losses=["labels", "boxes"],
    )


def _make_direct_loss_doq_inputs(
    *,
    with_text_mask: bool = True,
    ranking_values: torch.Tensor | None = None,
):
    bs = 2
    nq = 4
    max_text_len = 8
    total_tokens = 12

    text_mask = torch.tensor(
        [
            [True, True, True, False, False, False, False, False],
            [True, True, False, False, False, False, False, False],
        ],
        dtype=torch.bool,
    )

    base_logits = torch.randn(bs, nq, max_text_len)
    if with_text_mask:
        init_logits = base_logits.masked_fill(~text_mask.unsqueeze(1), float("-inf"))
    else:
        # Inject -inf entries even when text_mask is omitted.
        inf_mask = ~text_mask.unsqueeze(1)
        init_logits = base_logits.masked_fill(inf_mask, float("-inf"))

    pred_logits = init_logits.clone().detach().requires_grad_(True)

    one_hot = torch.zeros(bs, nq, max_text_len, dtype=torch.int64)
    one_hot[0, 0, 1] = 1
    one_hot[1, 1, 0] = 1

    if ranking_values is None:
        ranking_values = torch.linspace(0.2, 1.3, steps=bs * total_tokens).view(
            bs, total_tokens
        )
    ranking_metric = ranking_values.clone().detach().requires_grad_(True)
    selected_indices = torch.tensor([[0, 2, 5, 7], [1, 3, 6, 9]], dtype=torch.long)

    doq_out = DOQOutput(
        ranking_metric=ranking_metric,
        selected_indices=selected_indices,
    )

    outputs = {
        "pred_logits": torch.zeros(bs, nq, max_text_len),
        "doq_out": doq_out,
        "interm_outputs": {
            "pred_logits": pred_logits,
            "one_hot": one_hot,
            "text_mask": text_mask if with_text_mask else None,
        },
    }
    indices = [
        (torch.tensor([0], dtype=torch.long), torch.tensor([0], dtype=torch.long)),
        (torch.tensor([1], dtype=torch.long), torch.tensor([0], dtype=torch.long)),
    ]
    return outputs, indices, text_mask


class TestLossDOQMaskedInfStability(unittest.TestCase):
    def test_loss_doq_backward_finite_with_contrastive_masked_neg_inf(self):
        criterion = _build_doq_criterion(doq_weight=1.0)
        outputs, indices, text_mask = _make_direct_loss_doq_inputs(with_text_mask=True)

        criterion._prepare_doq_classification(outputs)
        res = criterion.get_loss(
            "labels", outputs["interm_outputs"], [], indices, 2.0
        )
        loss = res["loss_ce"]

        self.assertTrue(torch.isfinite(loss), f"loss_doq is not finite: {loss}")
        loss.backward()

        ranking_metric = outputs["doq_out"].ranking_metric
        selected_indices = outputs["doq_out"].selected_indices
        pred_logits = outputs["interm_outputs"]["pred_logits"]

        self.assertIsNotNone(ranking_metric.grad)
        self.assertTrue(torch.isfinite(ranking_metric.grad).all())
        selected_grads = torch.gather(ranking_metric.grad, 1, selected_indices)
        self.assertTrue(
            (selected_grads != 0).any(),
            "Expected non-zero gradients at selected DOQ indices.",
        )

        self.assertIsNotNone(pred_logits.grad)
        self.assertTrue(torch.isfinite(pred_logits.grad).all())
        masked_grads = pred_logits.grad[~text_mask.unsqueeze(1).expand_as(pred_logits)]
        self.assertTrue(torch.all(masked_grads == 0.0))

    def test_loss_doq_backward_finite_without_text_mask(self):
        criterion = _build_doq_criterion(doq_weight=1.0)
        outputs, indices, _ = _make_direct_loss_doq_inputs(with_text_mask=False)

        criterion._prepare_doq_classification(outputs)
        res = criterion.get_loss(
            "labels", outputs["interm_outputs"], [], indices, 2.0
        )
        loss = res["loss_ce"]

        self.assertTrue(torch.isfinite(loss), f"loss_doq is not finite: {loss}")
        loss.backward()

        ranking_metric = outputs["doq_out"].ranking_metric
        selected_indices = outputs["doq_out"].selected_indices
        pred_logits = outputs["interm_outputs"]["pred_logits"]

        self.assertIsNotNone(ranking_metric.grad)
        self.assertTrue(torch.isfinite(ranking_metric.grad).all())
        selected_grads = torch.gather(ranking_metric.grad, 1, selected_indices)
        self.assertTrue((selected_grads != 0).any())

        self.assertIsNotNone(pred_logits.grad)
        self.assertTrue(torch.isfinite(pred_logits.grad).all())
        inf_positions = ~torch.isfinite(pred_logits.detach())
        self.assertTrue(torch.all(pred_logits.grad[inf_positions] == 0.0))

    def test_loss_doq_zero_and_clamped_m_factor_with_neg_inf_logits(self):
        criterion = _build_doq_criterion(doq_weight=1.0)
        # Include exact 0.0, negative (clamped to 0.0), and positive entries so
        # forward would hit 0.0 * (-inf) = NaN without finite masking.
        ranking_values = torch.tensor(
            [
                [0.0, 0.5, -0.25, 0.4, 0.0, 0.8, 0.1, 0.0, 0.3, 0.2, 0.6, 0.9],
                [-0.1, 0.0, 0.7, 0.0, 0.2, 0.3, -0.5, 0.1, 0.4, 0.6, 0.8, 0.2],
            ],
            dtype=torch.float32,
        )
        outputs, indices, text_mask = _make_direct_loss_doq_inputs(
            with_text_mask=True,
            ranking_values=ranking_values,
        )

        criterion._prepare_doq_classification(outputs)
        res = criterion.get_loss(
            "labels", outputs["interm_outputs"], [], indices, 2.0
        )
        loss = res["loss_ce"]

        self.assertTrue(torch.isfinite(loss), f"loss_doq is not finite: {loss}")
        loss.backward()

        ranking_metric = outputs["doq_out"].ranking_metric
        pred_logits = outputs["interm_outputs"]["pred_logits"]

        self.assertIsNotNone(ranking_metric.grad)
        self.assertTrue(torch.isfinite(ranking_metric.grad).all())
        self.assertIsNotNone(pred_logits.grad)
        self.assertTrue(torch.isfinite(pred_logits.grad).all())
        masked_grads = pred_logits.grad[~text_mask.unsqueeze(1).expand_as(pred_logits)]
        self.assertTrue(torch.all(masked_grads == 0.0))

    def test_set_criterion_forward_backward_with_masked_neg_inf_interm_logits(self):
        criterion = _build_doq_criterion(doq_weight=1.0)
        bs = 2
        nq = 6
        max_text_len = 10
        total_tokens = 24

        text_mask = torch.zeros(bs, max_text_len, dtype=torch.bool)
        text_mask[0, :4] = True
        text_mask[1, :3] = True

        raw_interm_logits = torch.randn(bs, nq, max_text_len, requires_grad=True)
        # Mimic ContrastiveEmbed padding/masking with -inf.
        interm_logits = raw_interm_logits.masked_fill(
            ~text_mask[:, None, :], float("-inf")
        )
        interm_boxes = torch.rand(bs, nq, 4, requires_grad=True).clamp(0.05, 0.95)

        ranking_src = torch.rand(bs, total_tokens, requires_grad=True)
        ranking_metric = ranking_src + 0.1
        selected_indices = torch.arange(nq).unsqueeze(0).expand(bs, -1)

        outputs = {
            "pred_logits": torch.randn(bs, nq, max_text_len, requires_grad=True).masked_fill(
                ~text_mask[:, None, :], float("-inf")
            ),
            "pred_boxes": torch.rand(bs, nq, 4, requires_grad=True).clamp(0.05, 0.95),
            "token": [_MockTokenized(), _MockTokenized()],
            "max_text_len": max_text_len,
            "text_mask": text_mask,
            "doq_out": DOQOutput(
                ranking_metric=ranking_metric,
                selected_indices=selected_indices,
            ),
            "interm_outputs": {
                "pred_logits": interm_logits,
                "pred_boxes": interm_boxes,
            },
        }
        targets = [
            {
                "labels": torch.tensor([0, 1]),
                "boxes": torch.tensor([[0.2, 0.2, 0.1, 0.1], [0.5, 0.5, 0.2, 0.2]]),
            },
            {
                "labels": torch.tensor([0]),
                "boxes": torch.tensor([[0.7, 0.7, 0.1, 0.1]]),
            },
        ]
        cat_list = [["cat", "dog"], ["bird"]]
        captions = ["cat and dog", "bird"]

        losses = criterion(outputs, targets, cat_list, captions)
        total_loss = sum(
            losses[k] * criterion.weight_dict[k]
            for k in losses
            if k in criterion.weight_dict
        )
        self.assertTrue(torch.isfinite(total_loss))
        self.assertNotIn("loss_doq", losses)
        self.assertTrue(torch.isfinite(losses["loss_ce_interm"]))

        total_loss.backward()
        self.assertIsNotNone(ranking_src.grad)
        self.assertTrue(torch.isfinite(ranking_src.grad).all())
        self.assertTrue((ranking_src.grad[:, :nq] != 0).any())
        self.assertIsNotNone(raw_interm_logits.grad)
        self.assertTrue(torch.isfinite(raw_interm_logits.grad).all())


if __name__ == "__main__":
    unittest.main()
