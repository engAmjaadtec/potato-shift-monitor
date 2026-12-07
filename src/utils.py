"""Shared helpers: config loading, seeding, paths, logging."""
from __future__ import annotations

import json
import os
import random
import re
import time
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def _interpolate(value, scope: dict):
    """Replace ${key} with values from the same mapping (one level, repeated until stable)."""
    if isinstance(value, str):
        for _ in range(5):
            new = re.sub(r"\$\{(\w+)\}", lambda m: str(scope.get(m.group(1), m.group(0))), value)
            if new == value:
                break
            value = new
        return value
    if isinstance(value, dict):
        return {k: _interpolate(v, scope) for k, v in value.items()}
    if isinstance(value, list):
        return [_interpolate(v, scope) for v in value]
    return value


def load_config(path: str | os.PathLike | None = None, quick: bool | None = None, drive_root: str | None = None) -> dict:
    path = Path(path) if path else REPO_ROOT / "configs" / "config.yaml"
    with open(path) as f:
        cfg = yaml.safe_load(f)
    if drive_root:
        cfg["paths"]["drive_root"] = drive_root
    env_root = os.environ.get("MEAI_DRIVE_ROOT")
    if env_root and not drive_root:
        cfg["paths"]["drive_root"] = env_root
    cfg["paths"] = _interpolate(cfg["paths"], cfg["paths"])
    for env, key in (("MEAI_IMAGES", "images"), ("MEAI_SPLITS", "splits"), ("MEAI_RESULTS", "results"), ("MEAI_RAW", "raw")):
        if os.environ.get(env):
            cfg["paths"][key] = os.environ[env]
    cfg["data"] = _interpolate(cfg["data"], cfg["paths"])
    for k in ("splits", "results"):
        p = Path(cfg["paths"][k])
        cfg["paths"][k] = str(p if p.is_absolute() else REPO_ROOT / p)
    if quick is not None:
        cfg["quick"] = quick
    if cfg.get("quick"):
        q = cfg.get("quick_overrides", {})
        for k, v in q.items():
            if k in cfg.get("monitor", {}):
                cfg["monitor"][k] = v
            else:
                cfg[k] = v
    return cfg


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def ensure_dir(p) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(obj, path) -> None:
    ensure_dir(Path(path).parent)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=float)


def load_json(path):
    with open(path) as f:
        return json.load(f)


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self.t0


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)
