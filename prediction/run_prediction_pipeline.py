import argparse

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder

from utils.tfm.nanoTabPFN_utils import get_default_device
from utils.tfm.nanoTabPFN import NanoTabPFNModel

# target column of each test dataset
TARGETS = {"test_dataset_1": "area", "test_dataset_2": "disease", "test_dataset_3": "HasTumor"}
DEFAULT_CHECKPOINTS = {"nanotabpfn": "../utils/tfm/weights_08_10_2026.pt",
                       "gamformer": "../utils/tfm/gamformer_19_11_2026.pt"}


def parse_args():
    ap = argparse.ArgumentParser(description="Feature importance for one test dataset. "
                                             "Without arguments: nanoTabPFN on test_dataset_1 (original behaviour).")
    ap.add_argument("--model", choices=["nanotabpfn", "gamformer"], default="nanotabpfn")
    ap.add_argument("--dataset", choices=list(TARGETS), default="test_dataset_1")
    ap.add_argument("--checkpoint", default=None, help="defaults per model, see DEFAULT_CHECKPOINTS")
    ap.add_argument("--score", choices=["mean_abs", "range"], default=None,
                    help="gamformer only; default = value stored in the checkpoint config")
    ap.add_argument("--class-agg", choices=["mean", "max"], default=None, help="gamformer only")
    ap.add_argument("--out-dir", default="../data/test_results/")
    return ap.parse_args()


def load_data(name):
    test_dataset = pd.read_parquet("../data/test_data/" + name + ".parquet")
    target = TARGETS[name]
    X, y = test_dataset.drop(columns=[target]), test_dataset[target]
    encoder = LabelEncoder()
    y = encoder.fit_transform(y)
    X = X.apply(pd.to_numeric, errors="coerce")
    X_np = X.fillna(0.0).to_numpy(dtype=np.float32)
    return X, X_np, y


def nanotabpfn_importance(X_np, y, checkpoint_path, device):
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    model = NanoTabPFNModel(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    N, D = X_np.shape  # e.g. N rows, D=12 features

    # Prepare tensors: add batch dimension
    x = torch.from_numpy(X_np).float().unsqueeze(0).to(device)  # (1, N, D)
    y = torch.from_numpy(y).float().unsqueeze(0).to(device)  # (1, N)

    # All rows are “real”; all features are “real”
    row_mask = torch.ones((1, N), dtype=torch.bool, device=device)
    feature_mask = torch.ones((1, D), dtype=torch.bool, device=device)

    # Use at least one train and one test row for the internal TFM logic
    train_test_split_index = max(1, N - 1)

    with torch.no_grad():
        importance = model(
            (x, y),
            train_test_split_index=train_test_split_index,
            return_feature_importance=True,
            row_mask=row_mask,
            feature_mask=feature_mask,
        )  # shape: (1, D)
    return importance[0].cpu().numpy()  # (D,)


def gamformer_importance(X_np, y, checkpoint_path, device, score=None, class_agg=None):
    """GAMformer: all rows are context; importance from the per-feature shape functions."""
    from utils.tfm.gamformer import load_gamformer
    model = load_gamformer(checkpoint_path).to(device)
    if score is not None:
        model.config.score = score
    if class_agg is not None:
        model.config.class_agg = class_agg
    N, D = X_np.shape
    x = torch.from_numpy(X_np).float().unsqueeze(0).to(device)
    y = torch.from_numpy(y).long().unsqueeze(0).to(device)
    with torch.no_grad():
        importance = model((x, y), train_test_split_index=N, return_feature_importance=True)
    return importance[0].cpu().numpy()


def main():
    args = parse_args()
    name = args.dataset
    X, X_np, y = load_data(name)
    device = get_default_device()
    checkpoint = args.checkpoint or DEFAULT_CHECKPOINTS[args.model]

    if args.model == "nanotabpfn":
        feature_importance = nanotabpfn_importance(X_np, y, checkpoint, device)
        out_name = name + "_results.parquet"
    else:
        n_classes = len(np.unique(y))
        if n_classes != 2:
            print(f"{name}: unsupported for gamformer (non-binary target, {n_classes} classes). "
                  f"GAMformer is a classifier; only binary datasets are run on branch test_3.")
            return
        feature_importance = gamformer_importance(X_np, y, checkpoint, device, args.score, args.class_agg)
        out_name = name + "_gamformer_results.parquet"

    X_columns = list(X.columns)

    df = pd.DataFrame({
        "feature": X_columns,
        "importance_raw": feature_importance,
    })
    df = df.sort_values("importance_raw", ascending=False).reset_index(drop=True)

    imp = df["importance_raw"].to_numpy()
    imp_shifted = imp - imp.min()
    if imp_shifted.max() > 0:
        imp_norm = imp_shifted / imp_shifted.max()
    else:
        imp_norm = np.zeros_like(imp_shifted)

    df["importance_normalized"] = imp_norm
    df.to_parquet(args.out_dir.rstrip("/") + "/" + out_name, index=False)
    np.set_printoptions(precision=12, floatmode="unique", suppress=True)
    print(df["importance_raw"].to_numpy())
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
