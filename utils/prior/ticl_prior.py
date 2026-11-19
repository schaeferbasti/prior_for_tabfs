"""
On-the-fly synthetic classification prior used by GAMformer (microsoft/ticl, "baam" config).

ticl is installed from GitHub at a pinned commit (see requirements_test_3.txt). Importing
`ticl` normally runs `ticl/__init__.py`, which imports the prediction/training code and with it
wandb + mlflow (logging only). We only need the prior modules, so `_import_ticl_prior()`
registers `ticl` as a bare package (skipping its `__init__`) and stubs wandb/mlflow if absent.

Prior = ticl `get_dataloader(prior_type='prior_bag')`: MLP-SCM (weight 0.961) + GP (0.039),
each wrapped by ClassificationAdapterPrior (2..max_num_classes classes, ~20% of datasets with
categorical columns, uniform number of used features in 1..num_features).
All deviations from the ticl defaults are passed explicitly in `TiclPriorLoader.__init__`.
"""
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import torch

TICL_COMMIT = "4d60af2dcec2182b389d24bc889a0a32b7984e37"


def _import_ticl_prior():
    if "ticl.dataloader" in sys.modules:
        return sys.modules["ticl.model_configs"], sys.modules["ticl.dataloader"]
    spec = importlib.util.find_spec("ticl")
    if spec is None or not spec.submodule_search_locations:
        raise ImportError(f"ticl not installed: pip install 'ticl @ git+https://github.com/microsoft/ticl@{TICL_COMMIT}'")
    if "ticl" not in sys.modules:
        pkg = types.ModuleType("ticl")
        pkg.__path__ = list(spec.submodule_search_locations)
        sys.modules["ticl"] = pkg
    for name in ("wandb", "mlflow"):  # logging-only deps of ticl.utils / ticl.dataloader
        if name not in sys.modules and importlib.util.find_spec(name) is None:
            sys.modules[name] = types.ModuleType(name)
    import ticl.model_configs as model_configs
    import ticl.dataloader as dataloader
    return model_configs, dataloader


class TiclPriorLoader:
    """Yields batches dict(x=(B,R,D), y=(B,R) long with -100 = ignore, train_test_split_index=int).

    Args (deviations from ticl's baam defaults, which are 100 features / 1152 rows / batch 8 /
    min_eval_pos 2 / 8192 steps per epoch):
        num_features: max features per task (#used is uniform in 1..num_features).
        n_samples: rows per task (train + test).
        min_eval_pos: smallest number of train rows.
    """

    def __init__(self, num_steps: int, batch_size: int = 16, num_features: int = 30, n_samples: int = 256,
                 min_eval_pos: int = 16, max_num_classes: int = 10, device: str = "cpu", seed: int | None = None):
        model_configs, dataloader = _import_ticl_prior()
        cfg = model_configs.get_baam_default_config()
        prior_cfg = cfg["prior"]
        prior_cfg["num_features"] = num_features
        prior_cfg["n_samples"] = n_samples
        prior_cfg["classification"]["max_num_classes"] = max_num_classes
        prior_cfg["classification"]["num_classes"] = {"distribution": "uniform_int", "min": 2, "max": max_num_classes}
        dl_cfg = dict(cfg["dataloader"], batch_size=batch_size, num_steps=num_steps, min_eval_pos=min_eval_pos)
        self.config = {"prior": prior_cfg, "dataloader": dl_cfg, "ticl_commit": TICL_COMMIT}
        self.seed = seed
        self._dl = dataloader.get_dataloader(prior_cfg, dl_cfg, device=device)
        self.num_steps = num_steps
        self.max_num_classes = max_num_classes

    def __len__(self):
        return self.num_steps

    def __iter__(self):
        if self.seed is not None:
            _seed_all(self.seed)
        for (info, x, y), _target_y, split in self._dl:
            # ticl layout is (samples, batch, features); ours is (batch, samples, features)
            yield dict(
                x=x.transpose(0, 1).contiguous().float(),
                y=y.transpose(0, 1).contiguous().long(),
                train_test_split_index=int(split),
                categorical_features=(info or {}).get("categorical_features", []),
            )


def _seed_all(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def fixed_eval_batches(n_batches: int, seed: int = 12345, **kwargs) -> list[dict]:
    """A fixed, reproducible held-out set of prior batches for evaluation."""
    state = (torch.get_rng_state(), np.random.get_state(), __import__("random").getstate())
    try:
        return list(TiclPriorLoader(num_steps=n_batches, seed=seed, **kwargs))
    finally:
        torch.set_rng_state(state[0]); np.random.set_state(state[1]); __import__("random").setstate(state[2])
