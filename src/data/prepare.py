"""Step 1: scan datasets, map classes, resize, de-duplicate, split, write the datasheet.

Usage (Colab):
    python -m src.data.prepare --config configs/config.yaml --inspect      # print folder tree + class mapping only
    python -m src.data.prepare --config configs/config.yaml                # full run

Outputs:
    data/splits/potatocare.csv      path, raw_class, class6, label6, binary, group, split, fold
    data/splits/multiview.csv       path + inferred attributes (natural imaging-shift domain)
    data/splits/faria.csv           path, class6, binary (external set)
    results/datasheet.md + results/datasheet_counts.csv
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.model_selection import StratifiedGroupKFold

from src.utils import ensure_dir, load_config, log, set_seed

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


# ---------------------------------------------------------------- scanning
def scan_images(root: Path) -> pd.DataFrame:
    rows = []
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() in IMG_EXT and not p.name.startswith("."):
            rel = p.relative_to(root)
            rows.append({"src": str(p), "rel": str(rel), "folder": p.parent.name, "parts": "/".join(rel.parts[:-1])})
    return pd.DataFrame(rows)


def map_class(folder: str, keywords: dict) -> str:
    name = folder.lower()
    for cls, kws in keywords.items():
        if any(k in name for k in kws):
            return cls
    return "Other Defect"


def print_tree(root: Path, max_depth: int = 3) -> None:
    root = Path(root)
    if not root.exists():
        log(f"MISSING: {root}")
        return
    counts = Counter()
    for p in root.rglob("*"):
        if p.suffix.lower() in IMG_EXT:
            rel = p.relative_to(root).parts[:-1]
            counts["/".join(rel[:max_depth])] += 1
    log(f"{root}: {sum(counts.values())} images")
    for k, v in sorted(counts.items()):
        print(f"   {v:6d}  {k}")


# ---------------------------------------------------------------- resize + hash
def resize_all(df: pd.DataFrame, out_root: Path, size: int, prefix: str) -> pd.DataFrame:
    """Resize (shorter side -> size, centre crop) once, so every later step reads small files."""
    import imagehash

    ensure_dir(out_root)
    paths, hashes, ok = [], [], []
    for i, r in enumerate(df.itertuples()):
        dst = out_root / f"{prefix}_{i:06d}.jpg"
        try:
            if not dst.exists():
                im = Image.open(r.src)
                im = ImageOps.exif_transpose(im).convert("RGB")
                im = ImageOps.fit(im, (size, size), method=Image.BICUBIC)
                im.save(dst, quality=95)
            else:
                im = Image.open(dst).convert("RGB")
            hashes.append(int(str(imagehash.phash(im)), 16))
            paths.append(str(dst.relative_to(out_root.parent)))  # relative to paths.images
            ok.append(True)
        except Exception as e:  # unreadable file
            log(f"skip {r.src}: {e}")
            paths.append(None)
            hashes.append(0)
            ok.append(False)
        if (i + 1) % 1000 == 0:
            log(f"  {prefix}: {i + 1}/{len(df)} resized")
    df = df.copy()
    df["path"], df["phash"], df["ok"] = paths, hashes, ok
    return df[df["ok"]].drop(columns="ok").reset_index(drop=True)


def near_duplicate_groups(hashes: np.ndarray, threshold: int) -> np.ndarray:
    """Union-find over pairs with Hamming distance <= threshold (blocked, vectorised)."""
    h = np.asarray(hashes, dtype=np.uint64)
    n = len(h)
    parent = np.arange(n)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    block = 2048
    for s in range(0, n, block):
        x = h[s : s + block, None] ^ h[None, :]
        d = np.bitwise_count(x)
        ii, jj = np.nonzero(d <= threshold)
        ii = ii + s
        for a, b in zip(ii, jj):
            if a < b:
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[rb] = ra
    return np.array([find(i) for i in range(n)])


# ---------------------------------------------------------------- splits
def four_way_split(df: pd.DataFrame, fracs: dict, n_folds: int, seed: int) -> pd.DataFrame:
    """Group-aware, stratified 60/10/15/15 split + 5 CV folds inside train+val."""
    k = 20  # 5% chunks
    sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    chunk = np.empty(len(df), dtype=int)
    for c, (_, idx) in enumerate(sgkf.split(df, df["label6"], df["group"])):
        chunk[idx] = c
    n_train = round(fracs["train"] * k)
    n_val = round(fracs["val"] * k)
    n_calib = round(fracs["calib"] * k)
    split = np.where(chunk < n_train, "train", np.where(chunk < n_train + n_val, "val", np.where(chunk < n_train + n_val + n_calib, "calib", "pool")))
    df = df.copy()
    df["split"] = split
    df["fold"] = -1
    tv = df.index[df["split"].isin(["train", "val"])]
    sk = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for f, (_, idx) in enumerate(sk.split(df.loc[tv], df.loc[tv, "label6"], df.loc[tv, "group"])):
        df.loc[tv[idx], "fold"] = f
    return df


# ---------------------------------------------------------------- datasheet
def write_datasheet(df: pd.DataFrame, n_raw: int, n_dup_removed: int, out_dir: Path, raw_counts: pd.Series) -> None:
    ensure_dir(out_dir)
    counts = pd.crosstab(df["class6"], df["split"], margins=True, margins_name="total")
    counts = counts.reindex(columns=[c for c in ["train", "val", "calib", "pool", "total"] if c in counts.columns])
    counts.to_csv(out_dir / "datasheet_counts.csv")
    share = (df["class6"].value_counts(normalize=True) * 100).round(1)
    lines = [
        "# Datasheet: PotatoCare v2 as used in this study",
        "",
        "- Source: S. Islam, PotatoCare, Mendeley Data v2, doi:10.17632/7vm7xskfg4.2. Licence: CC BY 4.0.",
        f"- Images found: {n_raw}. Unreadable or duplicate images removed: {n_dup_removed}.",
        f"- Images used: {len(df)} in {df['group'].nunique()} near-duplicate groups (pHash).",
        f"- Binary defect share: {df['binary'].mean() * 100:.1f}% defective.",
        "- Missing data: no tabular fields; every image has one class label from its folder.",
        "- Split: group-aware stratified 60/10/15/15 (train/val/calib/pool); 5 CV folds inside train+val.",
        "",
        "## Raw classes (folder names) and their six-class mapping",
        "",
        "| Raw folder | Images | Mapped to |",
        "| --- | --- | --- |",
    ]
    m = df.groupby("raw_class")["class6"].first()
    for rc, n in raw_counts.items():
        lines.append(f"| {rc} | {n} | {m.get(rc, 'removed')} |")
    lines += ["", "## Six classes by split", "", counts.to_markdown(), "", "## Class balance (% of images)", "", share.to_markdown()]
    (out_dir / "datasheet.md").write_text("\n".join(lines))
    log(f"datasheet -> {out_dir / 'datasheet.md'}")


# ---------------------------------------------------------------- multi-view attributes
def add_multiview_attributes(df: pd.DataFrame, images_root: Path) -> pd.DataFrame:
    """device from the file-name pattern, background from the image border, severity from the folder."""
    import re

    from sklearn.cluster import KMeans

    names = df["src"].map(lambda p: Path(p).name)
    df = df.copy()
    df["device"] = np.where(names.str.match(r"^IMG\d{8}"), "phone_A", np.where(names.str.match(r"^IMG_\d{8}_"), "phone_B", "other"))
    feats = []
    for rel in df["path"]:
        x = np.asarray(Image.open(images_root / rel).convert("HSV"), dtype=np.float32)
        ring = np.concatenate([x[:12].reshape(-1, 3), x[-12:].reshape(-1, 3), x[:, :12].reshape(-1, 3), x[:, -12:].reshape(-1, 3)])
        feats.append([ring[:, 1].mean(), ring[:, 2].mean()])
    feats = np.asarray(feats)
    km = KMeans(2, n_init=10, random_state=0).fit(feats)
    bright = int(np.argmax(km.cluster_centers_[:, 1]))
    df["background"] = np.where(km.labels_ == bright, "white_paper", "concrete")
    df["border_v"] = feats[:, 1]
    df["variety"] = df["folder"].str.split("__").str[0]
    sev = df["folder"].str.extract(r"_(Mild|Moderate|Severe)$", expand=False)
    df["severity"] = sev.where(sev.notna(), np.where(df["folder"].str.contains("Healthy"), "None", "Full"))
    return df


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--inspect", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    d = cfg["data"]

    for key in ("potatocare_dir", "multiview_dir"):
        print_tree(Path(d[key]))
    pc = scan_images(Path(d["potatocare_dir"]))
    if pc.empty:
        raise SystemExit("PotatoCare not found: put it under paths.raw/potatocare_v2")
    pc["raw_class"] = pc["folder"]
    pc["class6"] = pc["raw_class"].map(lambda f: map_class(f, d["class_keywords"]))
    log("class mapping (raw folder -> six classes):")
    print(pc.groupby(["raw_class", "class6"]).size().to_string())
    if args.inspect:
        return

    raw_counts = pc["raw_class"].value_counts().sort_index()
    n_raw = len(pc)
    out_img = Path(cfg["paths"]["images"])
    pc = resize_all(pc, out_img / "potatocare", d["image_size"], "pc")
    groups = near_duplicate_groups(pc["phash"].to_numpy(), d["phash_threshold"])
    pc["group"] = groups
    # exact duplicates (distance 0) with conflicting labels are dropped; others kept but grouped
    conflict = pc.groupby("group")["class6"].transform("nunique") > 1
    n_conflict = int(conflict.sum())
    pc = pc[~conflict].reset_index(drop=True)
    classes = d["classes"]
    pc["label6"] = pc["class6"].map({c: i for i, c in enumerate(classes)})
    pc["binary"] = (pc["class6"] != "Healthy").astype(int)
    pc = four_way_split(pc, d["split_fractions"], d["n_folds"], cfg["seed"])
    ensure_dir(cfg["paths"]["splits"])
    cols = ["path", "rel", "raw_class", "class6", "label6", "binary", "group", "split", "fold"]
    pc[cols].to_csv(Path(cfg["paths"]["splits"]) / "potatocare.csv", index=False)
    log(f"PotatoCare: {len(pc)} images, groups={pc['group'].nunique()}, label-conflict groups dropped={n_conflict}")
    print(pd.crosstab(pc["class6"], pc["split"]))
    write_datasheet(pc, n_raw, n_raw - len(pc), Path(cfg["paths"]["results"]), raw_counts)

    # external / natural-shift sets: keep every path part so domains can be defined later
    for name, key, prefix in (("multiview", "multiview_dir", "mv"),):
        ext = scan_images(Path(d[key]))
        if ext.empty:
            log(f"{name}: not found, skipped")
            continue
        ext["class6"] = ext["folder"].map(lambda f: map_class(f, d["class_keywords"]))
        ext = resize_all(ext, out_img / name, d["image_size"], prefix)
        ext["binary"] = (ext["class6"] != "Healthy").astype(int)
        if name == "multiview":
            ext = add_multiview_attributes(ext, Path(cfg["paths"]["images"]))
            print(pd.crosstab(ext["background"], ext["device"]))
        ext.drop(columns=["phash", "src"]).to_csv(Path(cfg["paths"]["splits"]) / f"{name}.csv", index=False)
        log(f"{name}: {len(ext)} images -> data/splits/{name}.csv (check 'parts' to define background/device domains)")


if __name__ == "__main__":
    main()
