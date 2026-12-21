"""Build one shard of training data for the TabICLv2 feature-importance model.

Each table comes from the TabICLv2 graph prior (utils/prior/graph_labels.py) with the settings of
the released stage-1 classification pretraining (scripts/train_v2_clf_stage1.sh of tabicl), and is
labelled with the graph relevance and the TabICLv2 teacher scores (utils/fs/tabicl_teacher.py).

Run from the repo root, one shard per OAR array task:
    python -m pretraining.build_tabicl_fs_data --out-dir <dir> --shard 0 --n-tables 1000

HDF5 layout of ``<out-dir>/shard_<shard>.h5`` (N tables; tables are stored unpadded, flattened):
    X_flat (sum T*d,) float32, X_offset (N+1,)  table i: X_flat[X_offset[i]:X_offset[i+1]].reshape(T, d)
    y_flat (sum T,)  float32, y_offset (N+1,)   class indices
    seq_len, d, train_size, num_classes (N,)
    graph_label (N, max_features) int8          0/1/2, -1 = padding (see graph_labels.py)
    loco, single (N, max_features) float32      teacher scores, NaN = padding
    full_loss, prior_loss (N,) float32          teacher test log-loss with all / no features
Classification only.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from tabicl.prior.graph_lib._config import PriorConfig

from utils.fs.tabicl_teacher import load_tabicl, tabicl_teacher_scores
from utils.prior.graph_labels import LabeledGraphPrior


def make_prior(max_features: int, max_seq_len: int, n_jobs: int) -> LabeledGraphPrior:
    # stage-1 settings of tabicl's scripts/train_v2_clf_stage1.sh
    cfg = PriorConfig(filter_unpredictable_graphs=True, filter_unpredictable_datasets=True,
                      allow_act_warping=False, min_n_nodes=2, max_n_nodes=32, cauchy_dag_offset=0.0)
    return LabeledGraphPrior(batch_size=4, batch_size_per_gp=4, min_features=1, max_features=max_features,
                             max_classes=10, max_seq_len=max_seq_len, min_train_size=0.3, max_train_size=0.9,
                             seq_len_per_gp=True, config=cfg, n_jobs=n_jobs)


def teacher_scores_with_retry(teacher, X, y, train_size, args) -> dict:
    """Teacher scores; on CUDA out-of-memory, free the cache and retry with half the chunk size.

    The reduced chunk size is kept for the following tables (args.max_cells is updated)."""
    while True:
        try:
            return tabicl_teacher_scores(teacher, X, y, train_size, n_orders=args.n_orders,
                                         max_cells=args.max_cells, bf16=args.precision == "bf16")
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            if args.max_cells <= 50_000:
                raise
            args.max_cells //= 2
            print(f"CUDA out of memory, continuing with max_cells={args.max_cells}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--n-tables", type=int, default=1000)
    ap.add_argument("--max-features", type=int, default=100)
    ap.add_argument("--max-seq-len", type=int, default=1024)
    ap.add_argument("--n-orders", type=int, default=1, help="column orders averaged by the LOCO teacher")
    ap.add_argument("--max-cells", type=int, default=4_000_000, help="teacher chunk size in cells")
    ap.add_argument("--precision", choices=("tf32", "fp32", "bf16"), default="tf32",
                    help="teacher precision; bf16 distorts the scores (pretraining/compare_teacher_precision.py)")
    ap.add_argument("--n-jobs", type=int, default=4, help="CPU workers for the prior")
    ap.add_argument("--require-gpu", action="store_true", help="exit at once if no CUDA device is visible")
    ap.add_argument("--gpu-mem-fraction", type=float, default=0.45,
                    help="cap of this process's GPU memory, so that two jobs can share one GPU")
    args = ap.parse_args()

    # Workers of the prior draw their own seeds, so shards differ but are not exactly reproducible.
    np.random.seed(args.shard)
    torch.manual_seed(args.shard)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.require_gpu and device != "cuda":
        # e.g. a GPU of chimay31 that is not visible inside the job: the CPU would take many hours
        raise SystemExit("no CUDA device visible in this job; exiting so that the shard is rebuilt elsewhere")
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = args.precision == "tf32"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.gpu_mem_fraction)
    out = Path(args.out_dir) / f"shard_{args.shard:05d}.h5"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".h5.tmp")

    prior = make_prior(args.max_features, args.max_seq_len, args.n_jobs)
    teacher, _ = load_tabicl(device=device)
    M = args.max_features

    X_parts, y_parts, meta = [], [], {k: [] for k in ("seq_len", "d", "train_size", "num_classes", "full_loss", "prior_loss")}
    graph_label = np.full((args.n_tables, M), -1, dtype=np.int8)
    loco = np.full((args.n_tables, M), np.nan, dtype=np.float32)
    single = np.full((args.n_tables, M), np.nan, dtype=np.float32)

    n, t_gen, t_teach, t0 = 0, 0.0, 0.0, time.time()
    while n < args.n_tables:
        t = time.time()
        X, y, d, seq_lens, train_sizes, labels = prior.get_batch()
        Xs = list(X.unbind()) if X.is_nested else list(X)
        ys = list(y.unbind()) if y.is_nested else list(y)
        t_gen += time.time() - t

        t = time.time()
        for b in range(len(Xs)):
            if n >= args.n_tables:
                break
            db, tr = int(d[b]), int(train_sizes[b])
            Xb = Xs[b][:, :db].float().to(device)
            yb = ys[b].to(device)
            s = teacher_scores_with_retry(teacher, Xb, yb, tr, args)
            X_parts.append(Xb.cpu().numpy().ravel())
            y_parts.append(yb.cpu().numpy().astype(np.float32))
            for k, v in (("seq_len", Xb.shape[0]), ("d", db), ("train_size", tr), ("num_classes", int(yb.max()) + 1),
                         ("full_loss", s["full_loss"].item()), ("prior_loss", s["prior_loss"].item())):
                meta[k].append(v)
            graph_label[n, :db] = labels[b, :db].cpu().numpy()
            loco[n, :db] = s["loco"].cpu().numpy()
            single[n, :db] = s["single"].cpu().numpy()
            n += 1
        if device == "cuda":
            torch.cuda.synchronize()
        t_teach += time.time() - t
        if n % 100 < len(Xs):
            print(f"{n}/{args.n_tables} tables, {time.time() - t0:.0f}s", flush=True)

    with h5py.File(tmp, "w") as f:
        f.create_dataset("X_flat", data=np.concatenate(X_parts))
        f.create_dataset("X_offset", data=np.concatenate([[0], np.cumsum([p.size for p in X_parts])]).astype(np.int64))
        f.create_dataset("y_flat", data=np.concatenate(y_parts))
        f.create_dataset("y_offset", data=np.concatenate([[0], np.cumsum([p.size for p in y_parts])]).astype(np.int64))
        for k, v in meta.items():
            f.create_dataset(k, data=np.asarray(v, dtype=np.float32 if "loss" in k else np.int64))
        f.create_dataset("graph_label", data=graph_label)
        f.create_dataset("loco", data=loco)
        f.create_dataset("single", data=single)
        f.attrs.update({"max_features": M, "max_seq_len": args.max_seq_len, "n_orders": args.n_orders, "teacher_precision": args.precision,
                        "teacher": "tabicl-classifier-v2-20260212.ckpt", "prior": "tabicl graph_scm, stage-1 settings"})
    tmp.rename(out)  # a shard only appears once it is complete

    d_arr = np.asarray(meta["d"])
    print(f"\nwrote {out} ({out.stat().st_size / 2**20:.1f} MiB, {n} tables)")
    print(f"features per table: mean {d_arr.mean():.1f}, max {d_arr.max()}; rows: mean {np.mean(meta['seq_len']):.0f}")
    print(f"generation {t_gen / n:.2f} s/table, teacher {t_teach / n:.2f} s/table, total {(time.time() - t0) / n:.2f} s/table")
    if device == "cuda":
        print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    gl, lo, si = graph_label.ravel(), loco.ravel(), single.ravel()
    for k in (0, 1, 2):
        m = gl == k
        if m.any():
            print(f"graph label {k}: n={m.sum():5d}  loco median {np.median(lo[m]):+.4f}  single median {np.median(si[m]):+.4f}"
                  f"  share single > 0.01: {(si[m] > 0.01).mean():.2f}")


if __name__ == "__main__":
    main()
