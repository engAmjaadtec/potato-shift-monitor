"""Image sets ('domains') used everywhere: training splits, clean pool, corrupted pool, natural shift."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from PIL import Image

from src.data.corruptions import PARAMS, corrupt, parse_domain


def _splits(cfg) -> Path:
    return Path(cfg["paths"]["splits"])


def potatocare(cfg) -> pd.DataFrame:
    return pd.read_csv(_splits(cfg) / "potatocare.csv")


def all_domains(cfg, include_natural: bool = True) -> list[str]:
    names = ["calib", "pool"]
    for k in cfg["corruptions"]["types"]:
        for s in cfg["corruptions"]["severities"]:
            names.append(f"{k}-{s}")
    if include_natural:
        for name, spec in cfg.get("natural_domains", {}).items():
            if (_splits(cfg) / f"{spec['source']}.csv").exists():
                names.append(name)
    return names


def domain_table(cfg, name: str) -> pd.DataFrame:
    """Rows of one domain: path (relative to paths.images), class6, label6 (may be -1), binary."""
    classes = cfg["data"]["classes"]
    if name in ("train", "val", "calib", "pool", "trainval"):
        df = potatocare(cfg)
        keep = ["train", "val"] if name == "trainval" else [name]
        return df[df["split"].isin(keep)].reset_index(drop=True)
    kind, sev = parse_domain(name)
    if sev is not None:
        return domain_table(cfg, "pool")
    spec = cfg["natural_domains"][name]
    df = pd.read_csv(_splits(cfg) / f"{spec['source']}.csv")
    for word in spec.get("include", []):
        df = df[df["parts"].astype(str).str.lower().str.contains(word.lower())]
    for col, val in spec.get("where", {}).items():
        df = df[df[col].astype(str) == str(val)]
    df = df.copy()
    df["label6"] = df["class6"].map({c: i for i, c in enumerate(classes)}).fillna(-1).astype(int)
    if df.empty:
        raise ValueError(f"natural domain '{name}' matched no images: edit natural_domains in config.yaml")
    return df.reset_index(drop=True)


def load_image(cfg, rel_path: str, domain: str, index: int) -> Image.Image:
    img = Image.open(Path(cfg["paths"]["images"]) / rel_path).convert("RGB")
    kind, sev = parse_domain(domain)
    if sev is not None and kind in PARAMS:
        img = corrupt(img, kind, sev, index)
    return img
