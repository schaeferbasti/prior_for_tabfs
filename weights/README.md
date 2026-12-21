# Exported TabICL-FS weights

Written by `pretraining/export_tabicl_fs.py` (format `tabicl_fs/1`: TabICLv2 backbone config, weights of the
column embedder, row interaction and importance head; no ICL stage, no optimizer state). Load with
`torch.load(path, weights_only=True)`; SelectArena's `TabICLFSFeatureSelector` reads it from
`$SELECTARENA_TABICL_FS_CHECKPOINT` or `~/.cache/selectarena/tabicl_fs/tabicl_fs.pt`.

| file | run | data | step | val Spearman | val top-25 % overlap |
|---|---|---|---|---|---|
| `tabicl_fs_v1_full.pt` | v1_full (`ckpt_best.pt`) | v1: 50 shards x 2000 tables, TabICLv2 stage-1 classification prior, <= 1024 rows, <= 100 features, <= 10 classes | 12000 | 0.751 | 0.772 |

`tabicl_fs_v1_full.pt` is the model of the first SelectArena light run (2026-12-21, `benchmark_name: selectarena_tabicl_fs`).
