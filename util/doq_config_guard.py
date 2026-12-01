"""Startup validation for Dynamic Object Query classification variants."""

import math

_VALID_DOQ_CLS_LOSS_TYPES = {"logit_scale", "localization_consistency"}
_VALID_DOQ_CONSISTENCY_SCOPES = {"interm", "all"}
_VALID_DOQ_CONSISTENCY_QUALITY_TYPES = {"box_iou", "point_exp", "point_gaussian"}


def validate_doq_config(args):
    """Validate DOQ classification settings after merging CLI and file options."""
    legacy_coef = getattr(args, "doq_loss_coef", 0.0)
    if legacy_coef is not None and float(legacy_coef) != 0.0:
        raise ValueError(
            "doq_loss_coef is no longer supported. Use "
            "use_dynamic_query_selection and doq_cls_loss_type instead."
        )

    loss_type = getattr(args, "doq_cls_loss_type", "logit_scale")
    if loss_type not in _VALID_DOQ_CLS_LOSS_TYPES:
        choices = ", ".join(sorted(_VALID_DOQ_CLS_LOSS_TYPES))
        raise ValueError(
            f"Unknown doq_cls_loss_type={loss_type!r}; expected one of: {choices}."
        )

    scope = getattr(args, "doq_consistency_scope", "interm")
    if scope not in _VALID_DOQ_CONSISTENCY_SCOPES:
        choices = ", ".join(sorted(_VALID_DOQ_CONSISTENCY_SCOPES))
        raise ValueError(
            f"Unknown doq_consistency_scope={scope!r}; expected one of: {choices}."
        )

    quality_type = getattr(args, "doq_consistency_quality_type", "box_iou")
    if quality_type not in _VALID_DOQ_CONSISTENCY_QUALITY_TYPES:
        choices = ", ".join(sorted(_VALID_DOQ_CONSISTENCY_QUALITY_TYPES))
        raise ValueError(
            f"Unknown doq_consistency_quality_type={quality_type!r}; "
            f"expected one of: {choices}."
        )

    raw_sigma = getattr(args, "doq_consistency_point_sigma", 0.1)
    try:
        point_sigma = float(raw_sigma)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Invalid doq_consistency_point_sigma={raw_sigma!r}; expected finite value > 0."
        ) from exc
    if not math.isfinite(point_sigma) or point_sigma <= 0.0:
        raise ValueError(
            f"Invalid doq_consistency_point_sigma={raw_sigma!r}; expected finite value > 0."
        )

    return loss_type
