"""Step 4: run every classifier once on every domain and cache its outputs (the grid then needs no GPU).

    python -m src.layer1.cache --classifiers mobilenetv2,cnn_scratch,svm_rbf,rf,logreg,knn

Writes
    cache/preds/<classifier>.npz : <domain>__prob6 (calibrated), <domain>__yb, <domain>__y6
    cache/embed/rff.npz          : <domain>__phi, random Fourier features of MobileNetV2 (seed 0) embeddings
    results/layer1_shift.csv     : macro-F1 / defect recall / TPR / FPR per classifier and domain (figure F2)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.domains import all_domains
from src.layer1.metrics import summarize
from src.utils import ensure_dir, load_config, log

DEEP = ("mobilenetv2", "cnn_scratch", "mobilenetv2_noaug")


def deep_outputs(cfg, name: str, domains: list[str], seed: int = 0, want_embed: bool = False):
    import torch

    from src.layer1.deep import DEVICE, build, loader, predict, softmax

    ck = torch.load(Path(cfg["paths"]["models"]) / "deep" / f"{name}_seed{seed}.pt", map_location=DEVICE)
    model = build(ck["arch"], len(cfg["data"]["classes"])).to(DEVICE)
    model.load_state_dict(ck["state_dict"])
    out = {}
    for d in domains:
        o = predict(model, loader(cfg, d), want_embed=want_embed)
        out[d] = {"prob6": softmax(o["logits"], ck["T"]), "yb": o["binary"], "y6": o["label6"], "embedding": o.get("embedding")}
        log(f"  {name} on {d}: {len(o['binary'])} images")
    return out


def classical_outputs(cfg, name: str, domains: list[str]):
    import joblib

    from src.layer1.features import GROUPS, load_features

    model = joblib.load(Path(cfg["paths"]["models"]) / "classical" / f"{name}.joblib")
    groups = tuple(name.split("[")[1].rstrip("]").split("+")) if "[" in name else GROUPS  # e.g. svm_rbf[color+texture]
    n_classes = len(cfg["data"]["classes"])
    out = {}
    for d in domains:
        X, y6, yb = load_features(cfg, d, groups)
        p = np.zeros((len(X), n_classes))
        p[:, model.classes_] = model.predict_proba(X)
        out[d] = {"prob6": p, "yb": yb, "y6": y6}
    return out


def rff_from_embeddings(emb: dict, cfg, seed: int = 0) -> dict:
    """PCA-32 (fit on calib) -> standardise -> random Fourier features (Gaussian kernel, median bandwidth)."""
    from sklearn.decomposition import PCA

    mc = cfg["monitor"]
    pca = PCA(mc["pca_dim"], random_state=seed).fit(emb["calib"])
    zc = pca.transform(emb["calib"])
    mu, sd = zc.mean(0), zc.std(0) + 1e-6
    zc = (zc - mu) / sd
    rng = np.random.default_rng(seed)
    sub = zc[rng.choice(len(zc), min(1000, len(zc)), replace=False)]
    d2 = ((sub[:, None] - sub[None]) ** 2).sum(-1)
    bw = float(np.sqrt(np.median(d2[d2 > 0]) / 2))
    D = mc["rff_dim"]
    Wm = rng.normal(0, 1 / bw, (mc["pca_dim"], D))
    b = rng.uniform(0, 2 * np.pi, D)
    phi = {}
    for d, e in emb.items():
        z = (pca.transform(e) - mu) / sd
        phi[d] = (np.sqrt(2.0 / D) * np.cos(z @ Wm + b)).astype(np.float32)
    return phi, {"bandwidth": bw, "explained_variance": float(pca.explained_variance_ratio_.sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--classifiers", default="mobilenetv2,cnn_scratch,svm_rbf,rf,logreg,knn")
    ap.add_argument("--embed_from", default="mobilenetv2")
    args = ap.parse_args()
    cfg = load_config(args.config)
    domains = all_domains(cfg)
    cache = Path(cfg["paths"]["cache"])
    ensure_dir(cache / "preds")
    ensure_dir(cache / "embed")
    rows = []
    for clf in args.classifiers.split(","):
        path = cache / "preds" / f"{clf}.npz"
        need_embed = clf == args.embed_from and not (cache / "embed" / "rff.npz").exists()
        if path.exists() and not need_embed:
            log(f"{clf}: cache exists, skipped")
            z = np.load(path)
            out = {d: {"prob6": z[f"{d}__prob6"].astype(np.float32), "yb": z[f"{d}__yb"], "y6": z[f"{d}__y6"]} for d in domains if f"{d}__yb" in z}
        else:
            out = deep_outputs(cfg, clf, domains, want_embed=need_embed) if clf in DEEP else classical_outputs(cfg, clf, domains)
            np.savez_compressed(path, **{f"{d}__{k}": (v[k].astype(np.float16) if k == "prob6" else v[k]) for d, v in out.items() for k in ("prob6", "yb", "y6")})
            log(f"{clf}: cached {len(out)} domains -> {path}")
            if need_embed:
                phi, info = rff_from_embeddings({d: v["embedding"] for d, v in out.items()}, cfg)
                np.savez_compressed(cache / "embed" / "rff.npz", **{f"{d}__phi": p for d, p in phi.items()})
                log(f"embeddings -> rff.npz ({info})")
        for d, v in out.items():
            s = summarize(v["prob6"].astype(np.float32), v["y6"], v["yb"])
            pred = v["prob6"].argmax(1) != 0
            rows.append({"classifier": clf, "domain": d, **s, "tpr": float(pred[v["yb"] == 1].mean()), "fpr": float(pred[v["yb"] == 0].mean()), "n": len(v["yb"])})
    new = pd.DataFrame(rows)
    p = Path(ensure_dir(cfg["paths"]["results"])) / "layer1_shift.csv"
    if p.exists():  # merge with classifiers cached in earlier runs
        old = pd.read_csv(p)
        new = pd.concat([old[~old["classifier"].isin(new["classifier"])], new], ignore_index=True)
    new.to_csv(p, index=False)
    log("results/layer1_shift.csv written")


if __name__ == "__main__":
    main()
