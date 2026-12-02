# Handoff: Kumo encoder-only feature importance (branch `kumo_cls_test`)

*Last updated 2026-12-02*

The thesis work continues in [`schaeferbasti/tfm_fs`](https://github.com/schaeferbasti/tfm_fs). There, this method is
a candidate for part 2 (column-order symmetry): Kumo belongs to the TabICLv2 family, which is not column-order
invariant, while CD-PFN is.

## Method

- **Model:** NVIDIA Kumo-Tabular Large, pretrained and frozen; nothing is trained. Port of the co-worker's
  method (`m-herre/kumo-cls-studies`, 2026-11-13).
- **Importance of feature j:** shuffle column j's values across the context rows, run only the encoder (4 readout/CLS
  tokens per row), measure `mean ||E_shuffled − E|| / mean ||E||` (d + 1 passes). This is permutation importance,
  not a reordering of columns.
- **Selection:** keep a feature if it beats a shuffled copy of itself (`rule="shadow"`, default) or the stronger of
  two Gaussian noise columns (`rule="noise"`).

## Results

| | Kumo | Baseline |
|---|---|---|
| Prior, co-worker (1414 scorable tasks, CUDA) | AUC 0.839 | abs. Spearman 0.810 |
| Prior, local (6 of 30 tasks scorable, CPU) | AUC 0.846 | abs. Spearman 0.890 (n too small to compare) |
| Real data, 89 BeyondArena tasks: removal-curve mean rank | 3.59 | SHAP 2.03, permutation 2.21, MI 3.02, random 4.15 |
| Downstream CatBoost, 108 tasks: error ratio vs. all features | 1.0007 (shadow), 1.016 (noise) | – |

A sound training-free baseline, but not better than simple statistics on real data. The signal comes from the
labels (it collapses with shuffled labels or random weights).

## Code

| Path | What it is |
|---|---|
| `utils/fs/kumo_fs.py` | Load Kumo (`sdm`), `encoder_importance` (tensors), `KumoEncoder` + `select_features` (pandas) |
| `utils/prior/prior.py` | Graph-SCM prior tasks (`tabicl.prior.graph_lib`), relevant = shares an ancestor with y |
| `evaluation/run_evaluation_pipeline.py` | Per-task AUC vs. abs. Spearman on prior tasks: `python evaluation/run_evaluation_pipeline.py 0 100` |
| `prediction/run_prediction_pipeline.py` | Selection on the 3 test datasets → `data/test_results/` |

## Setup

- Env `feature-selection-benchmark` plus `sdm`:
  `pip install --no-deps "git+https://github.com/NVIDIA/structured-data-models.git@98f61289c7a4e1bce3b33771223ac2e123b63f19"`
- Weights `nvidia/Kumo-Tabular` (855 MB per head) download on first use; if stuck at 0 bytes, set `HF_HUB_DISABLE_XET=1`.
- About 170 s per task on CPU; larger evaluations need a GPU.

## Known gaps

- **Prior config differs:** the co-worker's `STAGE_CONFIG` is private. Here `PriorConfig` defaults with the three
  filters on give 79% relevant features and 40% scorable tasks (theirs: 87% / 32%). Ask for the exact config.
- CPU / fp32 instead of CUDA / fp16; local test parquet files instead of TabArena tasks.

## Other branches

- `nanotabpfn_fs_test`: v1, nanoTabPFN trained on LOCO importance (did not learn; see its `HANDOFF.md`).
- `gamformer_fs_test`: GAMformer-style model on the nanoTabPFN backbone.
- The earlier TabICLv2 + CLS-attention readout on this branch (AUC 0.60, did not learn) is at commit `2d231d0`.
