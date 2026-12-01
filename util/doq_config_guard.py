"""Startup validation for Dynamic Object Query classification variants."""

_VALID_DOQ_CLS_LOSS_TYPES = {"logit_scale", "localization_consistency"}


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
    return loss_type
