"""Train the TabICLv2 feature-importance model (utils/tfm/tabicl_fs.py) on shards from
pretraining/build_tabicl_fs_data.py.

Same training as the importance path of ``train`` in utils/tfm/nanoTabPFN.py: the model predicts one
score per feature, a masked SmoothL1 loss compares it with the teacher's score, and the gradient
flows through the whole network. Differences: the backbone starts from the pretrained TabICLv2,
the target combines two teacher scores (below), a listwise ranking loss can be added, part of the
tables is held out for validation, and checkpoints are written regularly so that a job killed at
its walltime can be resumed (rerun the same command).

Target per table (features of graph label 0 get 0):
    target = alpha * single / max(single) + (1 - alpha) * loco / max(loco),  both clipped at 0
``single`` (what a feature predicts alone) keeps every copy of a useful feature; ``loco`` (what
it adds to all others) marks the features with unique information.

Run from the repo root:
    python -m pretraining.train_tabicl_fs --data-dir <shards> --out-dir <run dir>
"""

from __future__ import annotations

import argparse
import json
import math
import signal
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from utils.tfm.tabicl_fs import TabICLFeatureImportanceModel


# ---------------------------------------------------------------------------- data
class ShardTables:
    """All tables of the shards in a directory; table k is (shard file, index in shard)."""

    def __init__(self, files: list[Path]):
        self.files = [h5py.File(f, "r") for f in files]
        self.index = [(s, i) for s, f in enumerate(self.files) for i in range(len(f["d"]))]

    def __len__(self):
        return len(self.index)

    def get(self, k: int) -> dict:
        s, i = self.index[k]
        f = self.files[s]
        T, d = int(f["seq_len"][i]), int(f["d"][i])
        a, b = f["X_offset"][i], f["X_offset"][i + 1]
        ya, yb = f["y_offset"][i], f["y_offset"][i + 1]
        return {
            "X": torch.from_numpy(f["X_flat"][a:b].reshape(T, d)),
            "y": torch.from_numpy(f["y_flat"][ya:yb]).long(),
            "single": torch.from_numpy(f["single"][i, :d]),
            "loco": torch.from_numpy(f["loco"][i, :d]),
            "graph_label": torch.from_numpy(f["graph_label"][i, :d].astype(np.int64)),
        }


def make_target(single: Tensor, loco: Tensor, graph_label: Tensor, alpha: float) -> Tensor:
    def scaled(v):
        v = v.clamp_min(0)
        return v / v.max().clamp_min(1e-8)
    t = alpha * scaled(single) + (1 - alpha) * scaled(loco)
    return t.masked_fill(graph_label == 0, 0.0)


def collate(tables: list[dict], alpha: float, max_rows: int, generator: torch.Generator) -> dict:
    """Pad features to the widest table; use the same random subset of rows count for all tables."""
    T = min(min(t["X"].shape[0] for t in tables), max_rows)
    H = max(t["X"].shape[1] for t in tables)
    B = len(tables)
    X = torch.zeros(B, T, H)
    y = torch.zeros(B, T, dtype=torch.long)
    target = torch.zeros(B, H)
    d = torch.zeros(B, dtype=torch.long)
    for b, t in enumerate(tables):
        rows = torch.randperm(t["X"].shape[0], generator=generator)[:T]
        db = t["X"].shape[1]
        X[b, :, :db] = t["X"][rows]
        y[b] = t["y"][rows]
        target[b, :db] = make_target(t["single"], t["loco"], t["graph_label"], alpha)
        d[b] = db
    return {"X": X, "y": y, "target": target, "d": d}


# ---------------------------------------------------------------------------- losses / metrics
def feature_mask(d: Tensor, H: int) -> Tensor:
    return torch.arange(H, device=d.device)[None] < d[:, None]


def masked_smooth_l1(pred: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    loss = F.smooth_l1_loss(pred, target, reduction="none") * mask
    return loss.sum() / mask.sum().clamp_min(1)


def listnet_loss(pred: Tensor, target: Tensor, mask: Tensor, tau: float = 0.1) -> Tensor:
    """Cross-entropy between the softmax rankings of target and prediction, per table."""
    neg = torch.finfo(pred.dtype).min
    p_t = F.softmax((target / tau).masked_fill(~mask, neg), dim=1)
    log_p = F.log_softmax(pred.masked_fill(~mask, neg), dim=1)
    return -(p_t * log_p.masked_fill(~mask, 0)).sum(1).mean()


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2:
        return float("nan")
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


@torch.no_grad()
def evaluate(model, tables: ShardTables, idx: list[int], args, device) -> dict:
    model.eval()
    g = torch.Generator().manual_seed(0)
    rho, prec, losses = [], [], []
    for start in range(0, len(idx), args.micro_batch):
        batch = collate([tables.get(k) for k in idx[start:start + args.micro_batch]], args.alpha, args.max_rows, g)
        X, y, target, d = (batch[k].to(device) for k in ("X", "y", "target", "d"))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda" and args.precision == "bf16"):
            pred = model(X, y, d).float()
        mask = feature_mask(d, X.shape[2])
        losses.append(masked_smooth_l1(pred, target, mask).item())
        for b in range(X.shape[0]):
            db = int(d[b])
            p, t = pred[b, :db].cpu().numpy(), target[b, :db].cpu().numpy()
            rho.append(spearman(p, t))
            k = max(1, math.ceil(db / 4))  # top quarter, like a small SelectArena budget
            prec.append(len(set(np.argsort(-p)[:k]) & set(np.argsort(-t)[:k])) / k)
    model.train()
    return {"val_loss": float(np.mean(losses)), "val_spearman": float(np.nanmean(rho)),
            "val_top25_overlap": float(np.mean(prec))}


# ---------------------------------------------------------------------------- training
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--val-fraction", type=float, default=0.05, help="share of tables held out")
    ap.add_argument("--max-val-tables", type=int, default=512, help="held-out tables evaluated (fixed subset)")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch-size", type=int, default=8, help="tables per optimizer step")
    ap.add_argument("--micro-batch", type=int, default=2, help="tables per forward pass (memory)")
    ap.add_argument("--max-rows", type=int, default=1024)
    ap.add_argument("--alpha", type=float, default=0.7, help="weight of `single` in the target")
    ap.add_argument("--rank-weight", type=float, default=0.5, help="weight of the listwise ranking loss")
    ap.add_argument("--lr-head", type=float, default=1e-4)
    ap.add_argument("--lr-backbone", type=float, default=1e-5)
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--head-only-steps", type=int, default=500, help="backbone frozen for the first steps")
    ap.add_argument("--from-scratch", action="store_true", help="random backbone init (ablation)")
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--ckpt-every", type=int, default=250)
    ap.add_argument("--precision", choices=("tf32", "fp32", "bf16"), default="tf32",
                    help="bf16 changes the pretrained TabICLv2's outputs a lot (compare_teacher_precision.py)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = args.precision == "tf32"
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    files = sorted(Path(args.data_dir).glob("shard_*.h5"))
    if not files:
        raise FileNotFoundError(f"no shard_*.h5 in {args.data_dir}")
    tables = ShardTables(files)
    perm = np.random.default_rng(1234).permutation(len(tables))  # fixed split, independent of --seed
    n_val = max(1, int(len(tables) * args.val_fraction))
    val_idx, train_idx = perm[:n_val].tolist(), perm[n_val:].tolist()
    val_idx = val_idx[: args.max_val_tables]  # all n_val stay out of training
    print(f"{len(files)} shards, {len(train_idx)} train / {len(val_idx)} val tables, device {device}", flush=True)

    model = TabICLFeatureImportanceModel(pretrained=not args.from_scratch).to(device)
    head = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
    backbone = [p for n, p in model.named_parameters() if n.startswith("backbone.")
                and not n.startswith("backbone.icl_predictor.")]  # ICL stage is not used
    for p in model.backbone.icl_predictor.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW([{"params": head, "lr": args.lr_head}, {"params": backbone, "lr": args.lr_backbone}],
                            weight_decay=0.01)
    base_lrs = [args.lr_head, args.lr_backbone]

    step, best = 0, -1.0
    ckpt_path = out / "ckpt_last.pt"
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step = ck["step"]
        rng = ck["rng"]
        best = ck.get("best_val_spearman", -1.0)
        print(f"resumed from step {step}", flush=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))

    def save(path=ckpt_path):
        tmp = path.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "rng": rng, "best_val_spearman": best,
                    "args": vars(args), "backbone_config": model.config}, tmp)
        tmp.rename(path)

    stop = {"flag": False}
    for sig in (signal.SIGTERM, signal.SIGUSR2):  # OAR sends a signal before the walltime kill
        signal.signal(sig, lambda *_: stop.update(flag=True))

    g = torch.Generator().manual_seed(args.seed + step)
    model.train()
    log = open(out / "log.csv", "a")
    t0 = time.time()
    while step < args.steps and not stop["flag"]:
        frozen = step < args.head_only_steps
        for p in backbone:
            p.requires_grad_(not frozen)
        scale = min(1.0, (step + 1) / args.warmup_steps) * 0.5 * (1 + math.cos(math.pi * step / args.steps))
        for group, lr in zip(opt.param_groups, base_lrs):
            group["lr"] = lr * scale

        opt.zero_grad(set_to_none=True)
        batch_idx = rng.choice(train_idx, size=args.batch_size, replace=False)
        total = 0.0
        for start in range(0, args.batch_size, args.micro_batch):
            batch = collate([tables.get(int(k)) for k in batch_idx[start:start + args.micro_batch]],
                            args.alpha, args.max_rows, g)
            X, y, target, d = (batch[k].to(device) for k in ("X", "y", "target", "d"))
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda" and args.precision == "bf16"):
                pred = model(X, y, d).float()
            mask = feature_mask(d, X.shape[2])
            loss = masked_smooth_l1(pred, target, mask)
            if args.rank_weight > 0:
                loss = loss + args.rank_weight * listnet_loss(pred, target, mask)
            (loss * X.shape[0] / args.batch_size).backward()
            total += loss.item() * X.shape[0] / args.batch_size
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1

        if step % 25 == 0:
            mem = f" | peak GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB" if device == "cuda" else ""
            print(f"step {step:6d} | loss {total:.4f} | {time.time() - t0:7.0f}s{mem}"
                  + (" | backbone frozen" if frozen else ""), flush=True)
        if step % args.ckpt_every == 0:
            save()
        if step % args.eval_every == 0 or step == args.steps:
            m = evaluate(model, tables, val_idx, args, device)
            print(f"step {step:6d} | " + " | ".join(f"{k} {v:.4f}" for k, v in m.items()), flush=True)
            log.write(json.dumps({"step": step, "train_loss": total, **m, "time": time.time() - t0}) + "\n")
            log.flush()
            if m["val_spearman"] > best:
                best = m["val_spearman"]
                save(out / "ckpt_best.pt")
    save()
    print(f"stopped at step {step} ({'signal' if stop['flag'] else 'done'}), checkpoint {ckpt_path}", flush=True)


if __name__ == "__main__":
    main()
