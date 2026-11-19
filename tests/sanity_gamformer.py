"""
Synthetic sanity check for GAMformer feature relevance (not a pytest file: needs a trained checkpoint).

Cases (binary y, N rows, all rows used as context), 20 seeds each:
  additive    : logit = 1.5*x0 + 2*(x1^2 - 1) + 2*sin(2*x2), 7 pure-noise features
  correlated  : additive + x10 = 0.9*x0 + noise (corr 0.9, irrelevant given x0)
                         + x11 = 0.9*x3 + noise (correlated with a noise feature)
  xor         : y = 1[x0*x1 > 0] (pure interaction, no main effects), 8 noise features, 10% label noise

Methods: GAMformer (mean_abs, range), nanoTabPFN v1 (the branch's LOCO model), RF permutation
importance (sklearn, fit on 70%, permuted on 30%) as a model-based reference.

Metrics per case (mean over seeds):
  AUC       : probability that a relevant feature outranks an irrelevant one
  top-k hit : fraction of the k relevant features among the top-k ranked
  extra for "correlated": mean rank of x10 (1 = most important) and importance(x10)/importance(x0)

Run from the repo root:  PYTHONPATH=. python tests/sanity_gamformer.py --checkpoint utils/tfm/gamformer_19_11_2026.pt
"""
import argparse
import json

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from utils.tfm.gamformer import load_gamformer
from utils.tfm.nanoTabPFN import NanoTabPFNModel


def make_case(case, n, rng):
    if case in ("additive", "correlated"):
        X = rng.standard_normal((n, 10))
        logit = 1.5 * X[:, 0] + 2 * (X[:, 1] ** 2 - 1) + 2 * np.sin(2 * X[:, 2])
        y = (logit + rng.logistic(size=n) > 0).astype(int)
        relevant = [0, 1, 2]
        if case == "correlated":
            x10 = 0.9 * X[:, 0] + np.sqrt(1 - 0.81) * rng.standard_normal(n)
            x11 = 0.9 * X[:, 3] + np.sqrt(1 - 0.81) * rng.standard_normal(n)
            X = np.column_stack([X, x10, x11])
    elif case == "xor":
        X = rng.standard_normal((n, 10))
        y = (X[:, 0] * X[:, 1] > 0).astype(int)
        flip = rng.random(n) < 0.1
        y[flip] = 1 - y[flip]
        relevant = [0, 1]
    else:
        raise ValueError(case)
    return X.astype(np.float32), y, relevant


def metrics(imp, relevant):
    D = len(imp)
    lab = np.zeros(D, dtype=int); lab[relevant] = 1
    k = len(relevant)
    top = np.argsort(-imp)[:k]
    ranks = np.empty(D, dtype=int); ranks[np.argsort(-imp)] = np.arange(1, D + 1)
    return {"auc": roc_auc_score(lab, imp), "topk": len(set(top) & set(relevant)) / k, "ranks": ranks}


def gam_scores(model, X, y):
    x = torch.from_numpy(X).unsqueeze(0)
    yt = torch.from_numpy(y).long().unsqueeze(0)
    with torch.no_grad():
        g = model.shape_functions(x, yt, X.shape[0])
        return {s: model.feature_importance(g, X.shape[0], score=s)[0].numpy() for s in ("mean_abs", "range")}


def nano_scores(model, X, y):
    x = torch.from_numpy(X).unsqueeze(0)
    yt = torch.from_numpy(y).float().unsqueeze(0)
    with torch.no_grad():
        return model((x, yt), train_test_split_index=X.shape[0] - 1, return_feature_importance=True)[0].numpy()


def rf_perm(X, y, seed):
    Xtr, Xte, ytr, yte = train_test_split(X, y, train_size=0.7, random_state=seed, stratify=y)
    rf = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1).fit(Xtr, ytr)
    return permutation_importance(rf, Xte, yte, n_repeats=5, random_state=seed, scoring="roc_auc").importances_mean


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="utils/tfm/gamformer_19_11_2026.pt")
    ap.add_argument("--nano-checkpoint", default="utils/tfm/weights_08_10_2026.pt")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    gam = load_gamformer(args.checkpoint)
    ck = torch.load(args.nano_checkpoint, map_location="cpu", weights_only=True)
    nano = NanoTabPFNModel(**ck["model_config"]); nano.load_state_dict(ck["model_state_dict"]); nano.eval()

    results = {}
    for case in ("additive", "correlated", "xor"):
        acc = {}
        for seed in range(args.seeds):
            rng = np.random.default_rng(seed)
            X, y, rel = make_case(case, args.n, rng)
            torch.manual_seed(seed)
            scores = gam_scores(gam, X, y)
            scores = {"gam_mean_abs": scores["mean_abs"], "gam_range": scores["range"],
                      "nanotabpfn_v1": nano_scores(nano, X, y), "rf_permutation": rf_perm(X, y, seed)}
            for meth, imp in scores.items():
                m = metrics(imp, rel)
                a = acc.setdefault(meth, {"auc": [], "topk": [], "rank_x10": [], "ratio_x10_x0": []})
                a["auc"].append(m["auc"]); a["topk"].append(m["topk"])
                if case == "correlated":
                    a["rank_x10"].append(m["ranks"][10])
                    a["ratio_x10_x0"].append(imp[10] / imp[0] if imp[0] != 0 else np.nan)
        results[case] = {meth: {k: float(np.nanmean(v)) for k, v in a.items() if v} | {"auc_std": float(np.std(a["auc"]))}
                         for meth, a in acc.items()}

    print(f"N={args.n} rows (all context), {args.seeds} seeds per case\n")
    for case, res in results.items():
        extra = case == "correlated"
        print(f"### {case}")
        print("| method | AUC (relevant > irrelevant) | top-k hit |" + (" mean rank of x10 (of 12) | imp(x10)/imp(x0) |" if extra else ""))
        print("|---|---|---|" + ("---|---|" if extra else ""))
        for meth, r in res.items():
            row = f"| {meth} | {r['auc']:.3f} ± {r['auc_std']:.3f} | {r['topk']:.2f} |"
            if extra:
                row += f" {r['rank_x10']:.1f} | {r['ratio_x10_x0']:.2f} |"
            print(row)
        print()
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
