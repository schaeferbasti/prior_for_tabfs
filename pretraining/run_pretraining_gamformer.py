"""
Pretrain the GAMformer-style model (utils/tfm/gamformer.py) from scratch on ticl's GAMformer prior.

Run from this folder:  PYTHONPATH=.. python run_pretraining_gamformer.py [--steps 20000] [--device cpu]
"""
import argparse
import json
import random
from dataclasses import asdict
from datetime import date

import numpy as np
import torch

from utils.prior.ticl_prior import TiclPriorLoader, fixed_eval_batches
from utils.tfm.gamformer import GAMformerConfig, GAMformerModel, logreg_baseline, train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--num-features", type=int, default=30)
    ap.add_argument("--n-samples", type=int, default=256)
    ap.add_argument("--min-eval-pos", type=int, default=16)
    ap.add_argument("--eval-batches", type=int, default=32)
    ap.add_argument("--steps-per-eval", type=int, default=250)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--checkpoint", default=f"../utils/tfm/gamformer_{date.today():%d_%m_%Y}.pt")
    for f, v in asdict(GAMformerConfig()).items():
        ap.add_argument(f"--{f.replace('_', '-')}", type=type(v), default=v)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    cfg = GAMformerConfig(**{f: getattr(args, f) for f in asdict(GAMformerConfig())})
    prior_kw = dict(batch_size=args.batch_size, num_features=args.num_features, n_samples=args.n_samples,
                    min_eval_pos=args.min_eval_pos, max_num_classes=cfg.max_classes)

    eval_batches = fixed_eval_batches(args.eval_batches, seed=12345, **prior_kw)
    lr_ref = logreg_baseline(eval_batches)
    print("held-out prior tasks, LogisticRegression reference:", json.dumps(lr_ref))

    prior = TiclPriorLoader(num_steps=args.steps, device="cpu", **prior_kw)
    model = GAMformerModel(cfg)
    print(f"model params: {sum(p.numel() for p in model.parameters()):,}  config: {asdict(cfg)}")
    model, history = train(
        model, prior, lr=args.lr, warmup_steps=args.warmup_steps, device=args.device,
        steps_per_eval=args.steps_per_eval, eval_batches=eval_batches, checkpoint_path=args.checkpoint,
        extra_checkpoint_info={"prior_config": prior.config, "train_args": vars(args), "logreg_reference": lr_ref},
    )
    print("final:", history[-1] if history else None, "| logreg:", lr_ref)


if __name__ == "__main__":
    main()
