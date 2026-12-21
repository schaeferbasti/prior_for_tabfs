"""Feature importance teachers (leave-one-feature-out and single-feature) with the pretrained TabICLv2 as the scoring model.

Same definition as ``utils/fs/fs.py``: importance_j = loss(table without feature j) - loss(full
table) on held-out rows, so a positive value means the feature helps. The model is TabICLv2 in
context instead of a fitted random forest, so one forward pass scores one feature set: all
``d`` reduced tables of one dataset go through the model as one batch.

TabICLv2 embeds features in groups of 3 that depend on the column order, so the result is
averaged over ``n_orders`` random column orders.

Classification only for now (the regression checkpoint predicts quantiles; its loss would be
the pinball loss).
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from torch import Tensor

from tabicl._model.tabicl import TabICL

CLASSIFIER_CHECKPOINT = "tabicl-classifier-v2-20260212.ckpt"
HF_REPO = "jingang/TabICL"


def load_tabicl(checkpoint: str | Path | None = None, device: str = "cpu") -> tuple[TabICL, dict]:
    """Pretrained TabICLv2 module and its config. Downloads the classifier checkpoint if none is given."""
    path = Path(checkpoint) if checkpoint else Path(hf_hub_download(repo_id=HF_REPO, filename=CLASSIFIER_CHECKPOINT))
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = TabICL(**ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device), ckpt["config"]


@torch.no_grad()
def _test_log_loss(model: TabICL, X: Tensor, y: Tensor, train_size: int, num_classes: int,
                   max_cells: int = 1_000_000, bf16: bool = False) -> Tensor:
    """Mean test log-loss per table. X: (B, T, H), y: (B, T) class indices.

    The batch is split into chunks of at most ``max_cells`` cells (B * T * H) to bound memory.
    ``bf16`` runs the model under bfloat16 autocast (CUDA only); the loss is computed in float32.
    """
    # TabICL has no dropout, so the training path computes the same function as inference and
    # accepts a batch of tables directly.
    model.train()
    B, T, H = X.shape
    chunk = max(1, max_cells // (T * H))
    losses = []
    for i in range(0, B, chunk):
        Xc, yc = X[i:i + chunk], y[i:i + chunk]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16 and X.is_cuda):
            logits = model(Xc, yc[:, :train_size].float())  # (b, T - train_size, max_classes)
        logits = logits[..., :num_classes].float()
        target = yc[:, train_size:].long()
        loss = F.cross_entropy(logits.reshape(-1, num_classes), target.reshape(-1), reduction="none")
        losses.append(loss.view(Xc.shape[0], -1).mean(dim=1))
    return torch.cat(losses)


def _class_prior_log_loss(y: Tensor, train_size: int, num_classes: int) -> Tensor:
    """Test log-loss of predicting the (Laplace-smoothed) training class frequencies: no features."""
    prior = torch.bincount(y[:train_size].long(), minlength=num_classes).float() + 1.0
    return (-torch.log(prior / prior.sum())[y[train_size:].long()]).mean()


@torch.no_grad()
def tabicl_teacher_scores(
    model: TabICL,
    X: Tensor,
    y: Tensor,
    train_size: int,
    n_orders: int = 2,
    max_cells: int = 1_000_000,
    bf16: bool = False,  # unreliable: see pretraining/compare_teacher_precision.py
    generator: torch.Generator | None = None,
) -> dict[str, Tensor]:
    """Teacher scores of every feature of one classification table.

    - ``loco``:   loss(all features but j) - loss(all features). What j adds to all the others;
                  near 0 for a feature with a near-copy in the table.
    - ``single``: loss(no features) - loss(only feature j). What j predicts on its own; high for
                  every copy of a useful feature.
    - ``full_loss``, ``prior_loss``: test log-loss with all features / with none.

    :param X: (T, d) features, the first ``train_size`` rows are the context.
    :param y: (T,) class indices.
    """
    T, d = X.shape
    num_classes = int(y.max().item()) + 1
    prior_loss = _class_prior_log_loss(y, train_size, num_classes)

    loco = torch.zeros(d, device=X.device)
    full_loss = torch.zeros((), device=X.device)
    for _ in range(n_orders):
        order = torch.randperm(d, generator=generator).to(X.device)
        Xo = X[:, order]
        full = _test_log_loss(model, Xo.unsqueeze(0), y.unsqueeze(0), train_size, num_classes, max_cells, bf16)[0]
        if d > 1:
            keep = ~torch.eye(d, dtype=torch.bool, device=X.device)  # row j: all columns but j
            X_red = torch.stack([Xo[:, keep[j]] for j in range(d)])  # (d, T, d-1)
            reduced = _test_log_loss(model, X_red, y.unsqueeze(0).expand(d, -1), train_size, num_classes, max_cells, bf16)
        else:  # without its only feature the model only sees the class frequencies
            reduced = prior_loss.view(1)
        loco[order] += reduced - full  # back to the original column positions
        full_loss += full

    # one column per table: the column order does not matter
    X_single = X.T.unsqueeze(-1)  # (d, T, 1)
    single_loss = _test_log_loss(model, X_single, y.unsqueeze(0).expand(d, -1), train_size, num_classes, max_cells, bf16)
    return {
        "loco": loco / n_orders,
        "single": prior_loss - single_loss,
        "full_loss": full_loss / n_orders,
        "prior_loss": prior_loss,
    }


def tabicl_loco_importance(model, X, y, train_size, n_orders=2, generator=None) -> tuple[Tensor, Tensor]:
    """(LOCO importance (d,), full-table test log-loss); see ``tabicl_teacher_scores``."""
    s = tabicl_teacher_scores(model, X, y, train_size, n_orders=n_orders, generator=generator)
    return s["loco"], s["full_loss"]
