# Handoff: TabFS v1 (nanoTabPFN + row pooling), branch `test`

*Last updated 2026-11-19 · branch `test` at `3b1523e` ("add: second test draft") · same commit as `origin/test`*

For the follow-up version (TabICLv2 backbone + CLS-attention readout, generator relevance labels), see `HANDOFF.md` on branch **`test_2`**. This file covers only **v1**, the code on this branch, and focuses on **why it doesn't learn**.

## TL;DR

- **Goal:** a tabular foundation model that returns **one importance score per feature** from a single forward pass over `(X, y)`, with no refitting.
- **v1 design:**
  - **Backbone:** nanoTabPFN, trained **from scratch**.
  - **Readout:** mean over rows of each feature's cell embeddings, then a small MLP, giving one score per feature.
  - **Targets:** leave-one-column-out (LOCO) importance from a Random Forest, on 100 tasks of the nanoTabPFN prior dump.
- **Status: it does not learn, not even on its training tasks.** Fresh check from 2026-11-19 (500 steps, the default settings):

  | | Per-task Spearman (pred vs. LOCO) | MSE | MSE of a constant | Within-task std of predictions (target ≈ 0.069) |
  |---|---|---|---|---|
  | Train tasks 0–31 | 0.05 | 0.0074 | 0.0097 | 0.004 |
  | Held-out tasks 32–99 | **−0.09** | 0.0108 | **0.0087** | 0.002 |

  - The model predicts **an almost constant value per task**: it learns task-level offsets, not a ranking of features.
  - On held-out tasks it is **worse than a constant**.
  - **Per-task z-scored targets don't fix it.** Train Spearman 0.13, train MSE 1.0005 against 1.0 for a constant, prediction std 0.0004. So it is not just target scale.
- **Root causes, ranked:**
  1. The row-mean readout erases almost all differences between features (measured, [§1](#1-the-readout-cannot-tell-features-apart-measured)).
  2. The data loader only ever serves tasks 0–31.
  3. The LOCO targets are mostly noise.
  4. The data is tiny and narrow.
  5. Nothing gives the backbone a reason to model the x↔y relationship.

  Details below.

---

## How the pipeline works (as committed)

```
old prior 300k_150x5_2.h5 ──(first 100 tasks)──> RF LOCO per feature ──> data/prior/loco_prior.h5
                                                                             │ (100 × 150 rows × 5 feats, binary y)
                                                                             ▼
X,y ─> FeatureEncoder (per-column z-score, Linear 1→96) ┐
y   ─> TargetEncoder (Linear 1→96)                      ├─> 3 × [attn over features, attn over rows, MLP]
                                                        ┘          │
                                       feature cells (B,R,D,E) ────┴─> mean over rows ─> MLP ─> score (B,D)
                                       loss: SmoothL1(score, LOCO)
```

| Path | Role |
|---|---|
| `pretraining/run_pretraining_pipeline.py` | **Rebuilds** the LOCO prior (100 tasks) on every run, then trains 2500 steps × 32 tasks at lr 4e-3 (schedule-free AdamW). Saves to `utils/tfm/weights_08_10_2026.pt` |
| `utils/prior/prior.py` | `build_loco_prior`: old prior → LOCO targets → HDF5 |
| `utils/fs/fs.py` | LOCO teacher: an RF on one 70/30 split. Binary → ΔAUC, multiclass → Δ(−log-loss), regression → Δ(−RMSE) |
| `utils/tfm/nanoTabPFN.py` | Model, including the `return_feature_importance` path and `train()` |
| `utils/tfm/nanoTabPFN_utils.py` | `PriorDumpDataLoader`, `iter_prior_tasks` |
| `prediction/run_prediction_pipeline.py` | Scores one test dataset (choose it by editing `name` and the target lines) |
| `data/prior/300k_150x5_2.h5` (1 GB) | nanoTabPFN prior dump: 300k tasks, 150 rows, ≤5 features, binary |
| `data/prior/new_prior.h5` | `MetaTabFS` leftover, not used |
| `utils/tfm/weights_01_10_2026.pt`, `weights_30_09_2026.pt` | Older checkpoints, not used |

**Running it.** Scripts use `../data/...` relative paths, so run them **from their own directory**, with `PYTHONPATH=..` and the conda env `feature-selection-benchmark`:

```bash
cd pretraining && PYTHONPATH=.. python run_pretraining_pipeline.py
cd prediction  && PYTHONPATH=.. python run_prediction_pipeline.py
```

---

## Problems, ranked by how much they block learning

### 1. The readout cannot tell features apart (measured)

`FeatureEncoder` z-scores each column over the rows, then applies `Linear(1→E)`. The mean over rows of a linear map of a zero-mean column is just the bias, so **at layer 0 the row-mean embedding is identical for every feature**. Any difference has to be built by the transformer, out of higher-order x·y interactions.

Measured at initialisation (32 tasks):

| Depth | Std across features of the row-mean embedding | Std of single cells |
|---|---|---|
| Input (layer 0) | **2.9e-8** | 0.52 |
| After block 1 | 0.032 | 0.53 |
| After block 3 | 0.028 | 0.43 |

- The head therefore sees 5 nearly identical vectors per task, so a constant prediction is the easy optimum. This matches the "constant per task" outputs above.
- Importance is a statement about the **relationship** between x_j and y, for example a correlation or a conditional dependence. A first-moment pooling of standardized cells only carries that information if the backbone puts it there explicitly.
- `self.feature_pooler` (MultiheadAttention) is computed and then **overwritten by the mean pool** (`nanoTabPFN.py:88-101`). It is dead code, and even used as written (self-attention, then mean) it would not fix this.
- **Ideas:**
  - A learned-query attention pool over rows per feature, conditioned on the y cells.
  - Pool statistics that are not first moments: mean *and* std, or the mean of (cell ⊙ y-cell).
  - Read the score from the y-token's attention over features, the same idea as the CLS readout on `test_2`.
  - Feed simple per-feature statistics (|corr(x, y)|, MI) into the head as a baseline.

### 2. The data loader always serves the same 32 tasks

- `PriorDumpDataLoader.total_tasks` is initialised to `0` and never set. So `if start >= self.total_tasks` is always true, and **every batch is tasks 0–31** (`nanoTabPFN_utils.py:29,41-44`).
- The other 68 tasks are never seen, and there is **no validation split or evaluation**. `eval_func=None`, so only the training loss is printed, which cannot reveal non-learning.
- Smaller loader bugs:
  - `num_datapoints_batch` is re-read with `self.pointer` instead of `start` (`:53`).
  - `train_test_split_index` comes from the first task of the batch only (`:70`).
  - There is no `feature_mask` or `row_mask`, so padding would leak in. Not triggered now, because every task has exactly 150 × 5.

### 3. The LOCO targets are mostly noise

- Each target is `AUC(all features) − AUC(without f)` from **one** RF fit on **one** 70/30 split of 150 rows, so it is scored on **45 validation rows**.
  - The standard error of an AUC on 45 rows is several hundredths, comparable to the target std (0.095).
  - An earlier session measured a seed-to-seed Spearman of only **0.22** for the same LOCO computation.
- **Redundancy:** two correlated useful features each get LOCO ≈ 0.
- **Task offsets dominate:** about a third of the target variance is between tasks (std of task means 0.051 vs. within-task std 0.069). An absolute loss rewards predicting the task offset, which is exactly what the model learns.
- 48% of targets are ≤ 0: removing the feature didn't hurt.
- **Ideas:**
  - Average over many repeats or splits.
  - Compute importance on a large fresh sample from the same generator.
  - Or switch to generator ground-truth relevance (done on `test_2`).
  - Use a **within-task ranking loss**, or per-task standardization, plus Spearman as the metric.

### 4. The data is tiny and narrow

- **100 tasks × 5 features = 500 target numbers**, of which only 160 are used (see #2). All tasks have exactly 5 features, 150 rows and a binary y.
- The full dump has 300k tasks, but LOCO is slow (an RF fit per feature, plus the full model), so `max_tasks=100`.
- `build_loco_prior` reruns on every `run_pretraining_pipeline.py` call.
- Its docstring says it uses "the training portion", but `iter_prior_tasks` returns **all 150 rows**. That is harmless, just misleading.

### 5. The backbone has no reason to model x ↔ y

- The model starts from random weights. The `Decoder` and the y-prediction path are never trained, and the only loss is a 5-number regression per task.
- nanoTabPFN normally learns x↔y interactions through millions of prediction tasks; here that pressure is missing.
- **Ideas:**
  - Initialise from pretrained nanoTabPFN weights.
  - Add the standard prediction loss as an auxiliary term (train/test split inside each task).
  - Or do both.

### 6. The loss

- `nn.SmoothL1Loss()` uses `reduction="mean"` by default, so `loss_per_element * feature_mask` multiplies a scalar. **The mask is a no-op**, and `sum() / n_valid` then just gives back the mean (`nanoTabPFN.py:291,344-349`).
  - It is harmless today (no padding). But padded features have NaN targets in `loco_prior.h5`, so the moment tasks with different numbers of features are mixed, the loss becomes NaN.
  - Fix: `reduction="none"`.
- With targets around 0.1, SmoothL1 (β = 1) is just 0.5·MSE, and a constant already gets 0.0097. The gradient signal for *within-task* differences is tiny.

### 7. Prediction is far out of distribution

The model was trained only on 150 rows × 5 numeric features with a binary {0, 1} y.

| Test set | Shape | Classes of y | Non-numeric columns |
|---|---|---|---|
| `test_dataset_1` (target `area`) | 517 × 12 | **251** (a continuous target, label-encoded) | 2 |
| `test_dataset_2` (target `disease`) | 306 × 35 | 18 | **34** |
| `test_dataset_3` (target `HasTumor`) | 62 × **1991** | 2 | 0 |

- Non-numeric columns are coerced to **NaN, then 0** (`run_prediction_pipeline.py:32-33`), so dataset 2 is almost all zeros.
- The label-encoded y is fed in as a raw float 0…250.
- `train_test_split_index = N−1` is used even though the importance path doesn't need a test row.
- `FeatureEncoder` divides by `std + 1e-20`: a constant column becomes 0/1e-20 and is then clipped to ±100.
- The checkpoint config is hardcoded inside `train()` (`nanoTabPFN.py:387-394`), so changing the model size in the pretraining script silently saves a wrong config.

### 8. Housekeeping

- The README to-do list and concept text are stale: it says attention pooling is used, but it isn't.
- `evaluation/` does not exist on this branch.
- `__pycache__/`, `.idea/` and `data/` are untracked; there is no `.gitignore`.

---

## Suggested order of fixes (if continuing v1 instead of `test_2`)

0. **Make it able to overfit.**
   - Fix the loader (#2) and use a learned-query attention pool or y-aware pooling (#1).
   - Then check that the model can fit **4 tasks** to Spearman ≈ 1 with per-task z-scored targets. Currently it can't fit 32.
   - Don't move on until this passes.
1. **Add evaluation.** Use a held-out task split, per-task Spearman against two baselines: a constant (Spearman undefined → 0) and |corr(x, y)| / an RF-MDI reference.
2. **Make the targets cleaner.** Average LOCO over ≥ 5 splits, or compute it on a large fresh sample from the same task, or use relevance labels. Use a within-task ranking or z-scored loss.
3. **Give the backbone a prediction objective** (auxiliary CE) and/or pretrained nanoTabPFN weights.
4. **Scale the data:** thousands of tasks, varied feature counts, with masks and `reduction="none"`.
5. **Fix prediction preprocessing:** categorical encoding, binning regression targets, all rows as context, matching feature counts.

On `test_2`, problems 1–6 were addressed by switching to TabICLv2 + CLS readout and generator labels. That version also didn't learn yet, but for different reasons; see its handoff.

---

### Recommended first step

1. Fix the loader (#2) and the pooling (#1).
2. Then check that the model can fit **4 tasks** almost perfectly: per-task Spearman ≈ 1, with per-task z-scored targets.
3. Change nothing else until that works. Otherwise the target, loss and data problems can't be told apart from the readout problem.

**Relation to `test_2`:** problem 1 has a parallel there. Its 9-parameter CLS-attention readout also could not fit a simple, fully visible per-feature target (the ANOVA F-statistic plateaued at Spearman ≈ 0.42). In both versions **the readout is the first suspect**. The TabICL readout fixes problems 2–6 of this list but not problem 1.

---

## Data facts (measured 2026-11-19)

**`data/prior/loco_prior.h5`** (built 2026-10-09 by `build_loco_prior`, `max_tasks=100`)

- Datasets: `X` (100, 150, 5), `y` (100, 150), `feature_importance` (100, 5), `num_datapoints`, `num_features`, `single_eval_pos`, `max_num_classes` (= [2], a placeholder), `source_task_id`.
- Attribute: `target_definition`.
- Every task has **5 features and 150 rows**. `single_eval_pos == num_datapoints == 150`, so the importance path has an empty test part.
- **Every task is binary**, with y ∈ {0, 1}. No NaN in X, y or the targets in the first batch, since nothing is padded.

LOCO targets (500 values):

| Statistic | Value |
|---|---|
| Mean | 0.0081 |
| Std | 0.0948 |
| Min / max | −0.511 / 0.546 |
| \|target\| < 0.01 | 15% |
| target > 0 | 52% |
| Mean within-task std | 0.069 |
| Std of the task means | 0.051 |

**`data/prior/300k_150x5_2.h5`** (the nanoTabPFN dump)

- `X` (300000, 150, 5), `y` (300000, 150), plus `num_datapoints`, `num_features`, `single_eval_pos`, `max_num_classes` (= [2]), `original_batch_size`, `problem_type`.
- In the first 1000 tasks, 996 have 5 features and 4 have 4.
- Every task has 150 rows. `single_eval_pos` varies from 15 upwards.

**Test datasets:** see the table under [#7](#7-prediction-is-far-out-of-distribution).

---

## Raw logs of the 2026-11-19 runs

**Default settings** (raw LOCO targets, 500 steps × 32 tasks, lr 4e-3, CPU, ~3.3 min):

```
time    38.9s | loss  0.0048
time    76.6s | loss  0.0041
time   115.1s | loss  0.0041
time   155.0s | loss  0.0040
time   194.5s | loss  0.0037
train tasks 0-31 : mean per-task Spearman 0.054  MSE 0.00741 vs const(train mean) 0.00966  pred std across feats 0.0041 (target 0.0695)
held-out 32-99   : mean per-task Spearman -0.085  MSE 0.01075 vs const(train mean) 0.00874  pred std across feats 0.0021 (target 0.0689)
```

**Per-task z-scored targets** (otherwise identical):

```
time    42.6s | loss  0.4471
time    80.0s | loss  0.4467
time   118.8s | loss  0.4294
time   157.4s | loss  0.5352
time   194.3s | loss  0.4471
train tasks 0-31 : mean per-task Spearman 0.128  MSE 1.00048 vs const(train mean) 1.00000  pred std across feats 0.0004 (target 1.0000)
```

- The loss does not decrease. The model ends at the constant-predictor MSE (1.0).
- The held-out line was not recorded for this run. It is uninformative anyway, since the model doesn't fit the training tasks.

**Pooling check** (untrained model, seed 0, tasks 0–31):

```
layer0  pooled-emb std across features: 2.87e-08  (cell std 5.15e-01)
block1 pooled-emb std across features: 3.16e-02  (cell std 5.33e-01)
block2 pooled-emb std across features: 2.93e-02  (cell std 4.87e-01)
block3 pooled-emb std across features: 2.82e-02  (cell std 4.34e-01)
```

---

## Reproducing the checks

Run the scripts from the **repo root** with `PYTHONPATH=.`, in the conda env `feature-selection-benchmark`:

```bash
PYTHONPATH=. python check_prior.py
```

- Each training check takes ~3 min on CPU.
- **Don't name a script `inspect.py`.** It shadows the standard-library `inspect` module, and importing `h5py` then fails.

### `check_prior.py`: prior statistics

```python
import h5py, numpy as np

with h5py.File("data/prior/loco_prior.h5") as f:
    print(list(f.keys()), dict(f.attrs))
    for k in f:
        print(k, f[k].shape, f[k].dtype)
    nf = f["num_features"][:]; nd = f["num_datapoints"][:]; sep = f["single_eval_pos"][:]
    print("num_features", np.unique(nf, return_counts=True))
    print("num_datapoints", np.unique(nd, return_counts=True))
    print("sep==nd", (sep == nd).all())
    imp = f["feature_importance"][:]; y = f["y"][:]; X = f["X"][:]
    v = imp[~np.isnan(imp)]
    print("imp: n=%d mean=%.4f std=%.4f min=%.4f max=%.4f |imp|<0.01: %.2f, >0: %.2f"
          % (len(v), v.mean(), v.std(), v.min(), v.max(), (abs(v) < 0.01).mean(), (v > 0).mean()))
    print("mean per-task std", np.nanmean(np.nanstd(imp, 1)),
          "std of task means", np.nanstd(np.nanmean(imp, 1)))
    b = slice(0, 32); mf = nf[b].max(); mr = nd[b].max()
    print("batch0 NaN X", np.isnan(X[b, :mr, :mf]).sum(), "NaN y", np.isnan(y[b, :mr]).sum(),
          "NaN imp", np.isnan(imp[b, :mf]).sum())
    yu = [len(np.unique(y[i, :nd[i]])) for i in range(len(nd))]
    print("n unique y per task", np.unique(yu, return_counts=True))

with h5py.File("data/prior/300k_150x5_2.h5") as f:
    for k in f:
        print("old", k, f[k].shape)
    print("old nf", np.unique(f["num_features"][:1000], return_counts=True))
    print("old sep", np.unique(f["single_eval_pos"][:1000])[:10])
```

### `quick_train.py`: train and evaluate

- Set `ZSCORE = True` for the per-task z-scored variant. It writes a modified copy of the prior to `/tmp/loco_z.h5`.
- The loader bug means training always uses tasks 0–31, so tasks 32–99 are held out "for free".

```python
import io, contextlib, shutil, h5py, numpy as np, torch
from scipy.stats import spearmanr
from utils.tfm.nanoTabPFN_utils import PriorDumpDataLoader
from utils.tfm.nanoTabPFN import NanoTabPFNModel, train

ZSCORE = False
torch.manual_seed(0); np.random.seed(0)
p = "data/prior/loco_prior.h5"
if ZSCORE:
    shutil.copy(p, "/tmp/loco_z.h5"); p = "/tmp/loco_z.h5"
    with h5py.File(p, "r+") as f:
        I0 = f["feature_importance"][:]
        f["feature_importance"][:] = (I0 - I0.mean(1, keepdims=True)) / (I0.std(1, keepdims=True) + 1e-8)

loader = PriorDumpDataLoader(p, num_steps=500, batch_size=32, device="cpu")
model = NanoTabPFNModel(96, 4, 192, 3, 2)
with contextlib.redirect_stdout(io.StringIO()) as out:
    model, _ = train(model, loader, lr=4e-3, steps_per_eval=100)
print(out.getvalue()[-600:])

with h5py.File(p) as f:
    X = torch.tensor(f["X"][:]); Y = torch.tensor(f["y"][:]); I = f["feature_importance"][:]
model.eval()
with torch.no_grad():
    P = model((X, Y), train_test_split_index=150, return_feature_importance=True).numpy()

def report(lo, hi, name):
    sp = [spearmanr(P[i], I[i])[0] for i in range(lo, hi)]
    mse = ((P[lo:hi] - I[lo:hi]) ** 2).mean()
    mse_const = ((I[0:32].mean() - I[lo:hi]) ** 2).mean()
    print(f"{name}: mean per-task Spearman {np.nanmean(sp):.3f}  MSE {mse:.5f} vs const(train mean) {mse_const:.5f}  "
          f"pred std across feats {P[lo:hi].std(1).mean():.4f} (target {I[lo:hi].std(1).mean():.4f})")

report(0, 32, "train tasks 0-31 ")
report(32, 100, "held-out 32-99   ")
```

### `pool_check.py`: do the row-mean embeddings differ between features?

```python
import h5py, torch
from utils.tfm.nanoTabPFN import NanoTabPFNModel

torch.manual_seed(0)
with h5py.File("data/prior/loco_prior.h5") as f:
    X = torch.tensor(f["X"][:32]); Y = torch.tensor(f["y"][:32])
m = NanoTabPFNModel(96, 4, 192, 3, 2).eval()
with torch.no_grad():
    h = m.feature_encoder(X, 150)
    print("layer0  pooled-emb std across features: %.2e  (cell std %.2e)" % (h.mean(1).std(1).mean(), h.std((1, 2)).mean()))
    src = torch.cat([h, m.target_encoder(Y.unsqueeze(-1), 150)], 2)
    for i, block in enumerate(m.transformer_blocks):
        src = block(src, 150)
        p = src[:, :, :5].mean(1)
        print(f"block{i+1} pooled-emb std across features: {p.std(1).mean():.2e}  (cell std {src[:, :, :5].std((1, 2)).mean():.2e})")
```

**Test-set shapes** (for #7):

```python
import pandas as pd
for i, t in [(1, "area"), (2, "disease"), (3, "HasTumor")]:
    d = pd.read_parquet(f"data/test_data/test_dataset_{i}.parquet"); X = d.drop(columns=[t])
    print(i, d.shape, "classes", d[t].nunique(), "non-numeric cols", (X.dtypes == object).sum())
```

---

## Branches

| Branch | Notes |
|---|---|
| `test` | **This file.** v1 at `3b1523e`, the same commit as `origin/test`. `HANDOFF.md` is untracked |
| `test_2` | v2: TabICLv2 + CLS-attention readout, generator relevance labels, gating objective. Has its own `HANDOFF.md` |
| `main` (`cd80534`) | Stubs out the LOCO loop as a `TODO`, which looks like an internship exercise. **Don't blindly merge into `main`** |
| `MetaTabFS` | Earlier metafeature approach; `data/prior/new_prior.h5` belongs to it |
