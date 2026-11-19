"""
GAMformer-style in-context learner (Mueller, Siems et al., arXiv:2410.04560; reference code
microsoft/ticl `ticl/models/gamformer.py`, "baam" with decoder_type="class_average").

One forward pass over the context (train) rows produces a GAM:
    logits_c(x) = intercept_c + sum_j f_jc(bin_j(x_j))
with one binned, non-parametric shape function f_j per feature (and class). Test rows are only
binned and looked up in the shape tables: they never enter the transformer, so there are no
cross-feature terms in the output.

Pipeline:
    x (B,R,D) --quantile bins from train rows--> one-hot (B,R,D,K) --Linear(K->E)--> cells
    + Embedding(y) on train rows --> nanoTabPFN TransformerEncoderLayer x L (features <-> rows)
    --> per (feature, class) mean of train-cell embeddings --> MLP(E->H->K) --> shapes (B,D,K,C)
    --> center (EBM convention) --> logits via table lookup.

The backbone layer is imported from utils/tfm/nanoTabPFN.py unchanged.
"""
import time
from dataclasses import dataclass, asdict, field
from pathlib import Path

import numpy as np
import schedulefree
import torch
import torch.nn.functional as F
from torch import nn

from utils.fs.gam_importance import gam_importance
from utils.tfm.nanoTabPFN import TransformerEncoderLayer

IGNORE = -100  # label of invalid prior tasks (ticl convention); also CE ignore_index


@dataclass
class GAMformerConfig:
    embedding_size: int = 128
    num_attention_heads: int = 4
    mlp_hidden_size: int = 256
    num_layers: int = 4
    n_bins: int = 32
    max_classes: int = 10
    decoder_hidden_size: int = 256
    # feature-relevance options (see utils/fs/gam_importance.py)
    score: str = "mean_abs"        # "mean_abs" | "range"
    class_agg: str = "mean"        # "mean" | "max"


# --------------------------------------------------------------------------------------------
# Binning
# --------------------------------------------------------------------------------------------
def bin_features(x: torch.Tensor, n_bins: int, train_test_split_index: int,
                 row_mask: torch.Tensor | None = None):
    """Quantile-bin every (task, feature) column using the training rows only.

    Args:
        x: (B, R, D) raw features; NaN allowed.
        n_bins: number of bins K.
        train_test_split_index: rows [:split] are the context/train rows that define the edges.
        row_mask: optional (B, R) bool, False = padded row (excluded from the edges).
    Returns:
        onehot: (B, R, D, K) float one-hot bin membership (NaN -> bin 0)
        edges:  (B, D, K-1) inner bin edges; bin(x) = #edges < x (searchsorted, right=False)
    """
    B, R, D = x.shape
    x_train = x[:, :train_test_split_index]
    if row_mask is not None:
        x_train = x_train.masked_fill(~row_mask[:, :train_test_split_index, None], float("nan"))
    q = torch.arange(1, n_bins, device=x.device, dtype=x.dtype) / n_bins
    edges = torch.nanquantile(x_train, q, dim=1)                 # (K-1, B, D)
    edges = torch.nan_to_num(edges, nan=0.0).permute(1, 2, 0).contiguous()   # (B, D, K-1)
    xt = x.transpose(1, 2).contiguous()                          # (B, D, R)
    isnan = torch.isnan(xt)
    idx = torch.searchsorted(edges, torch.nan_to_num(xt, nan=0.0))   # (B, D, R) in [0, K-1]
    idx = idx.masked_fill(isnan, 0)
    onehot = F.one_hot(idx, n_bins).transpose(1, 2).float()      # (B, R, D, K)
    return onehot, edges


# --------------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------------
class ContextOnlyEncoderLayer(TransformerEncoderLayer):
    """nanoTabPFN's layer (same parameters, same math) for the case where every row is context.

    The parent's forward also runs attention for the (here empty) test slice; an empty query
    crashes on MPS ("Placeholder tensor is empty"), so this override skips it.
    """

    def forward(self, src: torch.Tensor, train_test_split_index: int | None = None) -> torch.Tensor:
        B, R, C, E = src.shape
        s = src.reshape(B * R, C, E)
        s = self.self_attention_between_features(s, s, s, need_weights=False)[0] + s
        s = self.norm1(s.reshape(B, R, C, E))
        s = s.transpose(1, 2).reshape(B * C, R, E)
        s = self.self_attention_between_datapoints(s, s, s, need_weights=False)[0] + s
        s = self.norm2(s.reshape(B, C, R, E).transpose(2, 1))
        s = self.linear2(F.gelu(self.linear1(s))) + s
        return self.norm3(s)


class GAMformerModel(nn.Module):
    def __init__(self, config: GAMformerConfig | None = None, **kwargs):
        super().__init__()
        self.config = config if config is not None else GAMformerConfig(**kwargs)
        c = self.config
        E, K = c.embedding_size, c.n_bins
        self.bin_encoder = nn.Linear(K, E)
        # index max_classes = "no label" (ignored tasks) -> zero vector
        self.y_encoder = nn.Embedding(c.max_classes + 1, E, padding_idx=c.max_classes)
        self.transformer_blocks = nn.ModuleList(
            [ContextOnlyEncoderLayer(E, c.num_attention_heads, c.mlp_hidden_size) for _ in range(c.num_layers)])
        self.shape_decoder = nn.Sequential(
            nn.Linear(E, c.decoder_hidden_size), nn.GELU(), nn.Linear(c.decoder_hidden_size, K))

    # ----------------------------------------------------------------------------------------
    def shape_functions(self, x: torch.Tensor, y_train: torch.Tensor, train_test_split_index: int,
                        row_mask: torch.Tensor | None = None, feature_mask: torch.Tensor | None = None,
                        center: bool = True):
        """Builds the GAM from the context rows.

        center=False returns the raw decoder shapes and the plain log-prior intercept (for tests:
        both versions give the same softmax probabilities).

        Args:
            x: (B, R, D) all rows (train rows first).
            y_train: (B, >=split) integer labels of the train rows (extra entries are ignored).
        Returns dict with
            shapes    (B, D, K, C): centered shape values (C = max_classes)
            intercept (B, C)
            onehot    (B, R, D, K): bin membership of all rows
            edges     (B, D, K-1)
            class_mask(B, C) bool: classes present in the train rows
        """
        c = self.config
        split = train_test_split_index
        B, R, D = x.shape
        C = c.max_classes
        onehot, edges = bin_features(x, c.n_bins, split, row_mask)
        oh_tr = onehot[:, :split]                                            # (B, N, D, K)
        y_tr = y_train[:, :split].long()
        valid = (y_tr >= 0) & (y_tr < C)
        if row_mask is not None:
            valid = valid & row_mask[:, :split]
        y_idx = torch.where(valid, y_tr, torch.full_like(y_tr, C))
        fmask = (torch.ones(B, D, dtype=torch.bool, device=x.device) if feature_mask is None
                 else feature_mask.bool())

        # --- encoder: bins -> E, plus label embedding on every cell of the row
        h = self.bin_encoder(oh_tr) + self.y_encoder(y_idx)[:, :, None, :]    # (B, N, D, E)
        h = h * fmask[:, None, :, None]
        for block in self.transformer_blocks:
            h = block(h, train_test_split_index=split)

        # --- class_average summary: mean train-cell embedding per (feature, class)
        y_oh = F.one_hot(y_idx, C + 1)[..., :C].float()                     # (B, N, C)
        counts = y_oh.sum(1)                                                 # (B, C)
        class_mask = counts > 0
        summary = torch.einsum("bnc,bnde->bdce", y_oh, h) / counts.clamp_min(1)[:, None, :, None]
        raw = self.shape_decoder(summary).permute(0, 1, 3, 2)                # (B, D, K, C)

        # --- centering (EBM convention), moves offsets into the intercept; logits unchanged
        # up to a per-row constant across classes (softmax-invariant).
        cm = class_mask[:, None, None, :].float()
        raw = raw * cm * fmask[:, :, None, None]
        log_prior = torch.log((counts + 1) / (counts.sum(-1, keepdim=True) + C))
        if not center:
            return dict(shapes=raw, intercept=log_prior * class_mask, onehot=onehot, edges=edges,
                        class_mask=class_mask, feature_mask=fmask, train_valid=valid)
        occ = oh_tr * valid[:, :, None, None]                               # rows used for centering
        p = occ.sum(1) / occ.sum(1).sum(-1, keepdim=True).clamp_min(1)      # (B, D, K) occupancy
        mu = torch.einsum("bdk,bdkc->bdc", p, raw)                          # mean of f_j over train rows
        shapes = raw - mu[:, :, None, :]
        n_cls = class_mask.sum(-1).clamp_min(1)[:, None, None, None]
        shapes = (shapes - (shapes * cm).sum(-1, keepdim=True) / n_cls) * cm   # zero-sum over classes
        # intercept = smoothed log class prior + the per-class means removed from the shapes
        intercept = (log_prior + mu.sum(1)) * class_mask
        intercept = (intercept - intercept.sum(-1, keepdim=True)
                     / class_mask.sum(-1, keepdim=True).clamp_min(1)) * class_mask
        return dict(shapes=shapes, intercept=intercept, onehot=onehot, edges=edges,
                    class_mask=class_mask, feature_mask=fmask, train_valid=valid)

    @staticmethod
    def additive_logits(onehot: torch.Tensor, shapes: torch.Tensor, intercept: torch.Tensor,
                        class_mask: torch.Tensor, feature_mask: torch.Tensor | None = None) -> torch.Tensor:
        """logits[b,r,c] = intercept[b,c] + sum_j shapes[b, j, bin(x_rj), c]; absent classes -> -1e9."""
        if feature_mask is not None:
            onehot = onehot * feature_mask[:, None, :, None]
        logits = torch.einsum("brdk,bdkc->brc", onehot, shapes) + intercept[:, None, :]
        return logits.masked_fill(~class_mask[:, None, :], -1e9)

    def forward(self, src: tuple[torch.Tensor, torch.Tensor], train_test_split_index: int,
                return_feature_importance: bool = False, row_mask: torch.Tensor | None = None,
                feature_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Same signature as NanoTabPFNModel.forward.

        Returns test-row logits (B, R-split, max_classes), or with return_feature_importance=True
        the (B, D) shape-function relevance computed over the train rows (config.score/class_agg).
        """
        x, y = src
        if y.dim() == 3:
            y = y.squeeze(-1)
        g = self.shape_functions(x, y, train_test_split_index, row_mask, feature_mask)
        if return_feature_importance:
            return self.feature_importance(g, train_test_split_index, row_mask)
        oh_test = g["onehot"][:, train_test_split_index:]
        return self.additive_logits(oh_test, g["shapes"], g["intercept"], g["class_mask"], g["feature_mask"])

    def feature_importance(self, g: dict, train_test_split_index: int, row_mask=None,
                           score: str | None = None, class_agg: str | None = None) -> torch.Tensor:
        split = train_test_split_index
        rm = g["train_valid"] if row_mask is None else (g["train_valid"] & row_mask[:, :split])
        return gam_importance(g["shapes"], g["onehot"][:, :split], class_mask=g["class_mask"],
                              feature_mask=g["feature_mask"], row_mask=rm,
                              score=score or self.config.score, class_agg=class_agg or self.config.class_agg)


def load_gamformer(path, map_location="cpu") -> GAMformerModel:
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    model = GAMformerModel(GAMformerConfig(**ckpt["model_config"]))
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


# --------------------------------------------------------------------------------------------
# Training (CE on test rows, as nanoTabPFN's classification objective)
# --------------------------------------------------------------------------------------------
def prior_loss(model: GAMformerModel, batch: dict, device="cpu"):
    x = batch["x"].to(device)
    y = batch["y"].to(device)
    split = batch["train_test_split_index"]
    logits = model((x, y[:, :split]), train_test_split_index=split)
    target = y[:, split:]
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1), ignore_index=IGNORE)
    return loss, logits, target


@torch.no_grad()
def evaluate(model: GAMformerModel, batches: list[dict], device="cpu") -> dict:
    model.eval()
    tot_loss = tot_correct = tot_n = 0.0
    for b in batches:
        loss, logits, target = prior_loss(model, b, device)
        m = target != IGNORE
        n = m.sum().item()
        if n == 0:
            continue
        tot_loss += loss.item() * n
        tot_correct += (logits.argmax(-1)[m] == target[m]).sum().item()
        tot_n += n
    model.train()
    return {"val_ce": tot_loss / max(tot_n, 1), "val_acc": tot_correct / max(tot_n, 1)}


def logreg_baseline(batches: list[dict]) -> dict:
    """Per-task sklearn LogisticRegression on the same held-out prior tasks (sanity reference)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    ce = correct = n_tot = 0.0
    for b in batches:
        s = b["train_test_split_index"]
        for x, y in zip(b["x"].numpy(), b["y"].numpy()):
            if (y == IGNORE).all():
                continue
            xtr, ytr, xte, yte = x[:s], y[:s], x[s:], y[s:]
            sc = StandardScaler().fit(xtr)
            clf = LogisticRegression(max_iter=1000).fit(sc.transform(xtr), ytr)
            proba = np.full((len(yte), int(max(y.max(), ytr.max())) + 1), 1e-12)
            proba[:, clf.classes_] = np.clip(clf.predict_proba(sc.transform(xte)), 1e-12, 1)
            ce += -np.log(proba[np.arange(len(yte)), yte]).sum()
            correct += (proba.argmax(1) == yte).sum()
            n_tot += len(yte)
    return {"val_ce": ce / n_tot, "val_acc": correct / n_tot}


def train(model: GAMformerModel, prior, lr: float = 1e-3, warmup_steps: int = 500, device="cpu",
          steps_per_eval: int = 250, eval_batches: list[dict] | None = None, checkpoint_path=None,
          extra_checkpoint_info: dict | None = None, log=print):
    model.to(device)
    optimizer = schedulefree.AdamWScheduleFree(model.parameters(), lr=lr, warmup_steps=warmup_steps, weight_decay=0.0)
    model.train(); optimizer.train()
    history, train_time, run_loss, run_n = [], 0.0, 0.0, 0

    def save(step):
        if checkpoint_path is None:
            return
        optimizer.eval()
        path = Path(checkpoint_path); path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model_state_dict": model.state_dict(), "model_config": asdict(model.config),
                    "step": step, "train_time_s": train_time, "history": history,
                    **(extra_checkpoint_info or {})}, path)
        optimizer.train()

    step = -1
    try:
        for step, batch in enumerate(prior):
            t0 = time.time()
            loss, _, _ = prior_loss(model, batch, device)
            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                run_loss += loss.item(); run_n += 1
            optimizer.zero_grad()
            train_time += time.time() - t0
            if (step + 1) % steps_per_eval == 0:
                rec = {"step": step + 1, "time_s": train_time, "train_ce": run_loss / max(run_n, 1)}
                if eval_batches:
                    optimizer.eval()
                    rec.update(evaluate(model, eval_batches, device))
                    optimizer.train()
                history.append(rec)
                log(" | ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in rec.items()))
                run_loss, run_n = 0.0, 0
                save(step + 1)
    except KeyboardInterrupt:
        log("interrupted, saving")
    optimizer.eval()
    model.eval()
    save(step + 1)
    return model, history
