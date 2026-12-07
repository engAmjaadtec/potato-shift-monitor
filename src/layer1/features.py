"""Hand-crafted colour / texture / shape features inside an Otsu tuber mask.

    python -m src.layer1.features --domains all      # writes cache/features/<domain>.npz
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from joblib import Parallel, delayed
from scipy.stats import skew
from skimage.feature import graycomatrix, graycoprops, hog, local_binary_pattern
from skimage.measure import label, regionprops

from src.data.domains import all_domains, domain_table, load_image
from src.utils import ensure_dir, load_config, log

GROUPS = ("color", "texture", "shape")


def tuber_mask(rgb: np.ndarray) -> np.ndarray:
    """Otsu on the blurred grey image; keep the large component nearest the centre."""
    gray = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (5, 5), 0)
    _, m = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    h, w = m.shape
    # polarity: the tuber should cover the centre
    if m[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4].mean() < 127:
        m = 255 - m
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    lab_m = label(m > 0)
    if lab_m.max() == 0:
        return np.ones((h, w), bool)
    props = regionprops(lab_m)
    best = max(props, key=lambda r: r.area - 0.5 * np.hypot(r.centroid[0] - h / 2, r.centroid[1] - w / 2) ** 2 / max(h, 1))
    mask = lab_m == best.label
    if mask.mean() < 0.05:  # segmentation failed: use whole image
        return np.ones((h, w), bool)
    return mask


def color_features(rgb, mask):
    feats = []
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    for img, bins, ranges in ((hsv, (16, 8, 8), ((0, 180), (0, 256), (0, 256))), (lab, (8, 8, 8), ((0, 256),) * 3)):
        for c in range(3):
            v = img[..., c][mask].astype(np.float32)
            hist, _ = np.histogram(v, bins=bins[c], range=ranges[c])
            feats.extend(hist / max(hist.sum(), 1))
            feats.extend([v.mean(), v.std(), float(skew(v)) if v.std() > 0 else 0.0])
    return np.asarray(feats, np.float32)


def texture_features(rgb, mask):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    ys, xs = np.nonzero(mask)
    crop = gray[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    q = (crop // 8).astype(np.uint8)  # 32 grey levels
    glcm = graycomatrix(q, distances=[1, 3], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], levels=32, symmetric=True, normed=True)
    feats = []
    for prop in ("contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"):
        feats.extend(graycoprops(glcm, prop).mean(axis=1))
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    hist, _ = np.histogram(lbp[mask], bins=10, range=(0, 10))
    feats.extend(hist / max(hist.sum(), 1))
    return np.asarray(feats, np.float32)


def shape_features(rgb, mask):
    r = regionprops(mask.astype(np.uint8))[0]
    shape = [mask.mean(), r.eccentricity, r.solidity, r.extent, r.perimeter ** 2 / max(r.area, 1), r.axis_major_length / max(r.axis_minor_length, 1)]
    gray = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (64, 64))
    h = hog(gray, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2), feature_vector=True)
    return np.concatenate([np.asarray(shape, np.float32), h.astype(np.float32)])


def extract(img) -> dict:
    rgb = np.asarray(img.convert("RGB"))
    mask = tuber_mask(rgb)
    return {"color": color_features(rgb, mask), "texture": texture_features(rgb, mask), "shape": shape_features(rgb, mask)}


def _one(cfg, rel, domain, i):
    return extract(load_image(cfg, rel, domain, i))


def extract_domain(cfg, domain: str, n_jobs: int = -1) -> dict:
    df = domain_table(cfg, domain)
    out = Parallel(n_jobs=n_jobs, batch_size=32)(delayed(_one)(cfg, r, domain, i) for i, r in enumerate(df["path"]))
    arrays = {g: np.stack([o[g] for o in out]) for g in GROUPS}
    arrays["label6"] = df["label6"].to_numpy()
    arrays["binary"] = df["binary"].to_numpy()
    return arrays


def feature_path(cfg, domain) -> Path:
    return Path(cfg["paths"]["cache"]) / "features" / f"{domain}.npz"


def load_features(cfg, domain, groups=GROUPS):
    z = np.load(feature_path(cfg, domain))
    X = np.concatenate([z[g] for g in groups], axis=1)
    return X, z["label6"], z["binary"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--domains", default="all", help="'all' or comma list, e.g. trainval,calib,pool")
    args = ap.parse_args()
    cfg = load_config(args.config)
    names = ["trainval"] + all_domains(cfg) if args.domains == "all" else args.domains.split(",")
    ensure_dir(Path(cfg["paths"]["cache"]) / "features")
    for d in names:
        p = feature_path(cfg, d)
        if p.exists():
            log(f"features {d}: exists, skipped")
            continue
        arr = extract_domain(cfg, d)
        np.savez_compressed(p, **arr)
        log(f"features {d}: {arr['color'].shape[0]} images, dims " + ", ".join(f"{g}={arr[g].shape[1]}" for g in GROUPS))


if __name__ == "__main__":
    main()
