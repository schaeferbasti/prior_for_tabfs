"""Smoke test for the TabICLv2 feature-importance pipeline (run on a GPU node, ~minutes).

1. Generates labelled tables from the TabICLv2 graph prior (utils/prior/graph_labels.py).
2. Computes the TabICLv2 LOCO teacher importance per table (utils/fs/tabicl_teacher.py) and
   compares it with the graph labels.
3. Runs one training step of TabICLFeatureImportanceModel (utils/tfm/tabicl_fs.py) end to end
   and checks that gradients reach every stage of the backbone.

Run from the repo root:  python -m pretraining.smoke_test_tabicl_fs
"""

import time

import numpy as np
import torch
import torch.nn.functional as F
from tabicl.prior.graph_lib._config import PriorConfig

from utils.fs.tabicl_teacher import load_tabicl, tabicl_loco_importance
from utils.prior.graph_labels import LabeledGraphPrior
from utils.tfm.tabicl_fs import TabICLFeatureImportanceModel


def main(n_batches: int = 4, batch_size: int = 8, max_features: int = 30, seq_len: int = 512):
    torch.manual_seed(0)
    np.random.seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device} torch={torch.__version__}", torch.cuda.get_device_name() if device == "cuda" else "")

    # Settings of the released stage-1 classification pretraining (scripts/train_v2_clf_stage1.sh),
    # with smaller tables to keep this test short.
    cfg = PriorConfig(filter_unpredictable_graphs=True, filter_unpredictable_datasets=True,
                      allow_act_warping=False, min_n_nodes=2, max_n_nodes=32, cauchy_dag_offset=0.0)
    prior = LabeledGraphPrior(batch_size=batch_size, batch_size_per_gp=4, min_features=1,
                              max_features=max_features, max_classes=10, min_seq_len=seq_len - 64,
                              max_seq_len=seq_len, min_train_size=0.7, max_train_size=0.7,
                              config=cfg, n_jobs=4)
    teacher, _ = load_tabicl(device=device)

    batches, gen_time, teach_time = [], 0.0, 0.0
    per_label = {0: [], 1: [], 2: []}
    full_losses, chance_losses = [], []
    for _ in range(n_batches):
        t = time.time()
        X, y, d, _, train_sizes, labels = prior.get_batch()
        gen_time += time.time() - t

        t = time.time()
        imp = torch.zeros(X.shape[0], X.shape[2])
        for b in range(X.shape[0]):
            db, tr = int(d[b]), int(train_sizes[b])
            Xb, yb = X[b, :, :db].to(device), y[b].to(device)
            ib, full = tabicl_loco_importance(teacher, Xb, yb, tr, n_orders=2)
            imp[b, :db] = ib.cpu()
            full_losses.append(full.item())
            k = int(yb.max()) + 1
            chance_losses.append(float(np.log(k)))
            for j in range(db):
                per_label[int(labels[b, j])].append(ib[j].item())
        if device == "cuda":
            torch.cuda.synchronize()
        teach_time += time.time() - t
        batches.append((X, y, d, imp))

    n_tables = n_batches * batch_size
    print(f"\n{n_tables} tables, {seq_len - 64}-{seq_len} rows, <= {max_features} features")
    print(f"generation: {gen_time / n_tables:.2f} s/table   teacher: {teach_time / n_tables:.2f} s/table")
    print(f"teacher full-table test log-loss: mean {np.mean(full_losses):.3f} (chance: {np.mean(chance_losses):.3f})")
    for k, v in per_label.items():
        if v:
            a = np.array(v)
            print(f"graph label {k}: n={len(a):4d}  teacher importance mean {a.mean():+.4f}  "
                  f"median {np.median(a):+.4f}  share > 0.002: {(a > 0.002).mean():.2f}")

    # One end-to-end training step
    del teacher
    model = TabICLFeatureImportanceModel().to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5)
    X, y, d, imp = (t.to(device) for t in batches[0])
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t = time.time()
    with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
        pred = model(X, y, d)
    mask = torch.arange(X.shape[2], device=device)[None] < d[:, None]
    # per-table standardised teacher scores, as one option for the training target
    mean = (imp * mask).sum(1, keepdim=True) / mask.sum(1, keepdim=True)
    std = (((imp - mean) * mask) ** 2).sum(1, keepdim=True).div(mask.sum(1, keepdim=True)).sqrt() + 1e-6
    target = ((imp - mean) / std) * mask
    loss = (F.smooth_l1_loss(pred.float(), target, reduction="none") * mask).sum() / mask.sum()
    loss.backward()
    opt.step()
    if device == "cuda":
        torch.cuda.synchronize()
    print(f"\ntraining step: loss {loss.item():.4f}, {time.time() - t:.2f} s, batch {tuple(X.shape)}"
          + (f", peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB" if device == "cuda" else ""))
    for name, module in [("col_embedder", model.backbone.col_embedder),
                         ("row_interactor", model.backbone.row_interactor),
                         ("pooler", model.pooler), ("importance_head", model.importance_head)]:
        g = [p.grad.norm().item() for p in module.parameters() if p.grad is not None]
        print(f"  grad norm {name:16s}: {np.linalg.norm(g) if g else 0.0:.3e} ({len(g)} tensors with grad)")


if __name__ == "__main__":
    main()
