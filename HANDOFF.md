# Handoff: nanoTabPFN trained on LOCO importance (branch `nanotabpfn_fs_test`)

*Last updated 2026-12-02 · diagnosis measured 2026-11-19*

The thesis work continues in [`schaeferbasti/tfm_fs`](https://github.com/schaeferbasti/tfm_fs). This branch is a
possible later testbed for part 1 (effect of the prior), once it learns; CD-PFN is the working version of the same
idea and comes first. The long version of this handoff, with raw logs and check scripts, is at commit `bb73c73`.

## Design

- **Goal:** one importance score per feature from a single forward pass over `(X, y)`, no refitting.
- **Backbone:** nanoTabPFN, trained from scratch.
- **Readout:** mean over rows of each feature's cell embeddings, then an MLP.
- **Targets:** Random-Forest leave-one-column-out (LOCO) importance on 100 tasks of the nanoTabPFN prior dump
  (150 rows, 5 features, binary y).

## Status: it does not learn, not even its training tasks

| 500 steps, default settings | Per-task Spearman | MSE | MSE of a constant |
|---|---|---|---|
| Train tasks 0-31 | 0.05 | 0.0074 | 0.0097 |
| Held-out tasks 32-99 | -0.09 | 0.0108 | 0.0087 |

Predictions are almost constant within each task (std 0.004 vs. target 0.069): the model learns task offsets, not a
ranking. Per-task z-scored targets don't help (train Spearman 0.13, MSE = a constant's).

## Causes, ranked

1. **The readout can't tell features apart.** Columns are z-scored, then `Linear(1→E)`, so the row mean of every
   feature is the bias: std across features 3e-8 at layer 0, ~0.03 after 3 blocks. The attention pooler is computed
   and then overwritten by the mean (`nanoTabPFN.py:88-101`).
2. **The loader always serves tasks 0-31:** `total_tasks` stays 0 (`nanoTabPFN_utils.py:29,41-44`). No validation.
3. **LOCO targets are mostly noise:** one RF, one 70/30 split, 45 validation rows; seed-to-seed Spearman 0.22.
   A third of the variance is between tasks, which an absolute loss rewards.
4. **Data is tiny:** 100 tasks × 5 features, all 150 rows and binary y; the LOCO prior is rebuilt on every run.
5. **No pressure to model x↔y:** random init, no prediction loss.
6. **Loss mask is a no-op:** `SmoothL1Loss` with default `reduction="mean"` (`nanoTabPFN.py:291,344-349`); NaN as
   soon as tasks with different feature counts are mixed.
7. **Prediction is out of distribution:** non-numeric columns become 0 (`run_prediction_pipeline.py:32-33`), a
   continuous target is label-encoded into 251 classes, and the checkpoint config is hardcoded
   (`nanoTabPFN.py:387-394`).

## If continuing

1. Fix the loader (2) and the pooling (1): learned-query or y-aware pooling, or read the y token's attention.
2. Check that it can fit **4 tasks** to Spearman ≈ 1 with z-scored targets. Change nothing else until it does.
3. Then: held-out evaluation against a constant and |corr(x, y)|; cleaner targets (repeated LOCO or generator
   labels) with a within-task ranking loss; pretrained weights or an auxiliary prediction loss; more and wider tasks
   with masks and `reduction="none"`; fixed prediction preprocessing.

## Code

| Path | Role |
|---|---|
| `pretraining/run_pretraining_pipeline.py` | Builds the LOCO prior, trains 2500 steps × 32 tasks, lr 4e-3 |
| `utils/prior/prior.py` | `build_loco_prior`: prior dump → LOCO targets → `data/prior/loco_prior.h5` |
| `utils/fs/fs.py` | LOCO teacher (RF; ΔAUC / Δlog-loss / ΔRMSE) |
| `utils/tfm/nanoTabPFN.py`, `nanoTabPFN_utils.py` | Model with `return_feature_importance`, `train()`, data loader |
| `prediction/run_prediction_pipeline.py` | Scores one test dataset (edit `name` and target) |

Run each script from its own folder: `cd pretraining && PYTHONPATH=.. python run_pretraining_pipeline.py`
(env `feature-selection-benchmark`). The prior dump `data/prior/300k_150x5_2.h5` (1 GB) downloads with the curl
command in the README.

## Other branches

- `kumo_cls_test`: frozen Kumo encoder, shuffle importance (zero-shot), plus the earlier TabICLv2 CLS readout at
  `2d231d0`, whose 9-parameter readout also failed to fit a simple target. In both versions the readout is the
  first suspect.
- `gamformer_fs_test`: GAMformer-style model on the nanoTabPFN backbone.
- `main`: the student version; the LOCO loop is a TODO. Don't merge this branch into it.
