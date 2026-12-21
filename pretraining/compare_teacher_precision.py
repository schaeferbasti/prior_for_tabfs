"""Compare the TabICLv2 teacher scores in float32, TF32 and bfloat16 on the same tables (GPU).

Run from the repo root:  python -m pretraining.compare_teacher_precision
"""
import time

import numpy as np
import torch

from pretraining.build_tabicl_fs_data import make_prior
from utils.fs.tabicl_teacher import load_tabicl, tabicl_teacher_scores


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return np.corrcoef(ra, rb)[0, 1] if ra.std() > 0 and rb.std() > 0 else np.nan


def main(n_tables=16):
    np.random.seed(0)
    torch.manual_seed(0)
    prior = make_prior(max_features=100, max_seq_len=1024, n_jobs=4)
    teacher, _ = load_tabicl(device="cuda")
    tables = []
    while len(tables) < n_tables:
        X, y, d, _, train_sizes, _ = prior.get_batch()
        for b in range(len(d)):
            tables.append((X[b][:, : int(d[b])].float().cuda(), y[b].cuda(), int(train_sizes[b])))
    tables = tables[:n_tables]

    modes = {"fp32": dict(tf32=False, bf16=False), "tf32": dict(tf32=True, bf16=False),
             "bf16": dict(tf32=False, bf16=True)}
    res = {}
    for name, m in modes.items():
        torch.backends.cuda.matmul.allow_tf32 = m["tf32"]
        torch.backends.cudnn.allow_tf32 = m["tf32"]
        torch.cuda.synchronize(); t = time.time()
        out = []
        for i, (X, y, tr) in enumerate(tables):
            s = tabicl_teacher_scores(teacher, X, y, tr, n_orders=1, max_cells=4_000_000, bf16=m["bf16"],
                                      generator=torch.Generator().manual_seed(i))
            out.append({k: v.cpu().numpy() for k, v in s.items()})
        torch.cuda.synchronize()
        res[name] = (out, (time.time() - t) / n_tables)

    ref = res["fp32"][0]
    print(f"{n_tables} tables, mean d {np.mean([t[0].shape[1] for t in tables]):.1f}")
    for name, (out, sec) in res.items():
        line = f"{name}: {sec:.2f} s/table"
        for k in ("single", "loco"):
            diff = np.concatenate([np.abs(o[k] - r[k]) for o, r in zip(out, ref)])
            rho = np.nanmean([spearman(o[k], r[k]) for o, r in zip(out, ref)])
            med = np.median(np.concatenate([o[k] for o in out]))
            line += f" | {k}: median {med:+.4f}, max |diff| to fp32 {diff.max():.4f}, spearman to fp32 {rho:.3f}"
        line += f" | full_loss mean {np.mean([o['full_loss'] for o in out]):.4f}"
        print(line, flush=True)


if __name__ == "__main__":
    main()
