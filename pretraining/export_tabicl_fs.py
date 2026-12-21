"""Export a trained TabICLv2 feature-importance model for SelectArena's TabICLFSFeatureSelector.

Keeps what inference needs: the backbone config and the weights of the column embedder, the row
interaction and the importance head. The ICL stage (``backbone.icl_predictor``, unused for the
importance and frozen in training) and the optimizer state are dropped, so the file is small. The
file holds only tensors, numbers and strings, so it loads with ``torch.load(weights_only=True)``.

Run from the repo root (seconds on the front end, no GPU needed):
    python -m pretraining.export_tabicl_fs --ckpt <run dir>/ckpt_best.pt
The default output is where SelectArena looks for it: ~/.cache/selectarena/tabicl_fs/tabicl_fs.pt
(or set SELECTARENA_TABICL_FS_CHECKPOINT to another path).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

FORMAT = "tabicl_fs/1"
DEFAULT_OUT = Path.home() / ".cache" / "selectarena" / "tabicl_fs" / "tabicl_fs.pt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="ckpt_best.pt or ckpt_last.pt of train_tabicl_fs.py")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--num-pool-heads", type=int, default=4, help="as in TabICLFeatureImportanceModel")
    args = ap.parse_args()

    ckpt_path = Path(args.ckpt).resolve()
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = {k: v.float().contiguous() for k, v in ck["model"].items() if not k.startswith("backbone.icl_predictor.")}
    train_args = ck.get("args", {})
    log = ckpt_path.parent / "log.csv"
    metrics = {}
    if log.exists():  # metrics of the evaluation at the checkpoint's step
        for line in log.read_text().splitlines():
            row = json.loads(line)
            if row["step"] == ck["step"]:
                metrics = {k: float(v) for k, v in row.items() if k.startswith("val_")}
    export = {
        "format": FORMAT,
        "backbone_config": ck["backbone_config"],
        "num_pool_heads": args.num_pool_heads,
        "state_dict": state,
        # what the model was trained on; the selector reads max_rows / max_features / max_classes
        "train": {
            "max_rows": int(train_args.get("max_rows", 1024)),
            "max_features": 100,  # build_tabicl_fs_data.py --max-features
            "max_classes": int(ck["backbone_config"]["max_classes"]),
            "precision": str(train_args.get("precision", "tf32")),
        },
        "source": {"checkpoint": str(ckpt_path), "step": int(ck["step"]),
                   "train_args": json.dumps(train_args), **metrics},
    }
    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    torch.save(export, tmp)
    tmp.rename(out)
    n = sum(v.numel() for v in state.values())
    print(f"exported step {ck['step']} ({n / 1e6:.2f} M parameters, {metrics or 'no metrics'}) to {out}")


if __name__ == "__main__":
    main()
