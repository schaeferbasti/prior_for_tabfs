## 2026-12-21 – v1 data completion and full retrain

- Overnight v1 (logs/overnight_v1.log): training job 37336 finished on 33/50 shards
  (val_spearman 0.750, top25 overlap 0.768) -> tabicl_fs_runs/v1, kept for comparison.
- 17 shards were missing (0 2 3 7-11 28-36): round-1 rebuild (37214) timed out on chimay32 (12-core
  tasks put 4 per A100; 2 h walltime, a shard needs ~2.3 h), rounds 2-3 (37302, 37319) skipped every
  shard because oarstat fails inside jobs and an unknown lock owner meant "skip".
- Fixed `pretraining/build_tabicl_fs_data_array.oar`: unknown-state locks are taken over; walltime 2 h -> 4 h.
  Removed the 17 stale locks. `pretraining/overnight_v1.sh` takes BUILD_ARRAYS / RUN / LOG from the env and
  rebuilds with the 24-core array script.
- Note: `oarsub -S -l ...` does NOT override the script's `#OAR -l`, it adds a moldable alternative and OAR
  may pick the shorter one. Change the header instead.
- Running: driver pid 450338 (log logs/v1_full.log), rebuild array 37359-37375 (submitted with 2 h walltime
  before the header fix; timeouts are rebuilt in rounds 2-3 with 4 h), then training into
  tabicl_fs_runs/v1_full (20000 steps, all 50 shards).
- Next: compare v1 vs v1_full, then SelectArena adapter + light classification benchmark.
- Update (08:30): at the user's request cancelled 37359 and the first driver. Resubmitted with one task per A100
  (sharing a GPU gives no throughput; ~42 min/shard alone): array 37376 (11 shards, chimay33, /gpu=1/core=24) and
  37387 (6 shards, chimay32, /gpu=1/core=47, 190 cores in all, under the 192-core default quota), walltime 1:30,
  submitted without -S so the script's #OAR -l is not added. Driver restarted with BUILD_ARRAYS="37376 37387"
  (log logs/v1_full.log): fills any remaining gaps, then trains into tabicl_fs_runs/v1_full.
- SelectArena export prepared (see SelectArena HANDOFF.md, 2026-12-21): pretraining/export_tabicl_fs.py writes the weights SelectArena's
  TabICLFSFeatureSelector loads (~/.cache/selectarena/tabicl_fs/tabicl_fs.pt); pretraining/selectarena_check_tabicl_fs.oar runs its checks.
  After v1_full: export ckpt_best.pt, run the checks, submit the light run (configs/benchmark_tabicl_fs_light.yaml).
