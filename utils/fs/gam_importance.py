"""
Feature relevance from GAM shape functions.

shapes: (B, D, K, C)  value of f_j at bin k for class c (already centered, see GAMformerModel)
onehot_train: (B, R, D, K)  one-hot bin membership of the training (context) rows
"""
import torch

SCORES = ("mean_abs", "range")
CLASS_AGGS = ("mean", "max")


def gam_importance(shapes: torch.Tensor, onehot_train: torch.Tensor, class_mask: torch.Tensor | None = None,
                   feature_mask: torch.Tensor | None = None, row_mask: torch.Tensor | None = None,
                   score: str = "mean_abs", class_agg: str = "mean") -> torch.Tensor:
    """Returns (B, D) relevance scores.

    score:
        "mean_abs": EBM-style mean over training rows of |f_j(x_j)|.
        "range":    max - min of f_j over the bins occupied by at least one training row.
    class_agg: how to combine the per-class scores ("mean" or "max") over the classes present in
        the task (class_mask, (B, C) bool). For binary tasks with class-centered shapes the two
        classes have mirrored shapes, so both options give the same result.
    """
    if score not in SCORES:
        raise ValueError(f"score must be one of {SCORES}, got {score!r}")
    if class_agg not in CLASS_AGGS:
        raise ValueError(f"class_agg must be one of {CLASS_AGGS}, got {class_agg!r}")
    B, D, K, C = shapes.shape
    oh = onehot_train.float()
    if row_mask is not None:
        oh = oh * row_mask[:, :, None, None].float()
    counts = oh.sum(1)                                                     # (B, D, K)
    n_rows = counts.sum(-1, keepdim=True).clamp_min(1)                     # (B, D, 1)

    if score == "mean_abs":
        p = counts / n_rows                                                # bin occupancy
        per_class = torch.einsum("bdk,bdkc->bdc", p, shapes.abs())         # (B, D, C)
    else:
        occupied = (counts > 0).unsqueeze(-1)                              # (B, D, K, 1)
        big = torch.finfo(shapes.dtype).max
        hi = shapes.masked_fill(~occupied, -big).amax(2)
        lo = shapes.masked_fill(~occupied, big).amin(2)
        per_class = torch.where(occupied.any(2), hi - lo, torch.zeros_like(hi))

    if class_mask is None:
        class_mask = torch.ones(B, C, dtype=torch.bool, device=shapes.device)
    cm = class_mask[:, None, :]                                            # (B, 1, C)
    if class_agg == "mean":
        imp = (per_class * cm).sum(-1) / cm.sum(-1).clamp_min(1)
    else:
        imp = per_class.masked_fill(~cm, float("-inf")).amax(-1)
        imp = torch.where(torch.isfinite(imp), imp, torch.zeros_like(imp))

    if feature_mask is not None:
        imp = imp.masked_fill(~feature_mask.bool(), 0.0)
    return imp
