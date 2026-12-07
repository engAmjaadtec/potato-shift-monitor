"""Classical baselines on hand-crafted features: majority, LR, RBF-SVM, RF, k-NN.

5-fold group-aware CV inside train+val for tuning and for mean +- std (P2 feedback);
final model refit on all of train+val; tested once on the clean stream pool.

    python -m src.layer1.classical               # all models + feature-group ablation
"""
from __future__ import annotations

import argparse
import pickle
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.data.domains import domain_table, load_image
from src.layer1.features import GROUPS, extract, feature_path, load_features
from src.layer1.metrics import cost_weighted_error, summarize
from src.utils import ensure_dir, load_config, log, set_seed


def make_models(cw: str | None, seed: int) -> dict:
    return {
        "majority": (Pipeline([("clf", DummyClassifier(strategy="most_frequent"))]), {}),
        "logreg": (
            Pipeline([("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=3000, class_weight=cw))]),
            {"clf__C": [0.01, 0.1, 1, 10]},
        ),
        "svm_rbf": (
            Pipeline([("sc", StandardScaler()), ("clf", SVC(kernel="rbf", class_weight=cw, random_state=seed))]),
            {"clf__C": [1, 10, 100], "clf__gamma": ["scale", 1e-3]},
        ),
        "rf": (
            Pipeline([("clf", RandomForestClassifier(n_estimators=300, class_weight=cw, n_jobs=-1, random_state=seed))]),
            {"clf__max_depth": [None, 20], "clf__min_samples_leaf": [1, 3]},
        ),
        "knn": (
            Pipeline([("sc", StandardScaler()), ("pca", PCA(n_components=50, random_state=seed)), ("clf", KNeighborsClassifier(weights="distance"))]),
            {"clf__n_neighbors": [3, 7, 15]},
        ),
    }


def full_proba(model, X, n_classes: int) -> np.ndarray:
    """predict_proba with columns for all classes (a class missing from training gets 0)."""
    p = model.predict_proba(X)
    out = np.zeros((len(X), n_classes))
    out[:, model.classes_] = p
    return out


def fit_one(name, base, grid, X, y, folds, cfg):
    t0 = time.perf_counter()
    search = GridSearchCV(base, grid or {"clf__strategy": ["most_frequent"]}, scoring="f1_macro", cv=PredefinedSplit(folds), refit=False, n_jobs=-1)
    search.fit(X, y)
    best = search.best_index_
    fold_scores = [search.cv_results_[f"split{i}_test_score"][best] for i in range(cfg["data"]["n_folds"])]
    params = search.best_params_
    final = clone(base).set_params(**params)
    if name == "svm_rbf":
        final.set_params(clf__probability=True)
    t1 = time.perf_counter()
    final.fit(X, y)
    train_time = time.perf_counter() - t1
    return final, params, fold_scores, train_time, time.perf_counter() - t0


def latency_ms(cfg, model, groups, n: int = 50) -> float:
    """CPU ms per tuber at batch size 1, including feature extraction."""
    df = domain_table(cfg, "pool").head(n)
    imgs = [load_image(cfg, r, "pool", i) for i, r in enumerate(df["path"])]
    t0 = time.perf_counter()
    for im in imgs:
        f = extract(im)
        model.predict_proba(np.concatenate([f[g] for g in groups])[None, :])
    return (time.perf_counter() - t0) / len(imgs) * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--models", default="majority,logreg,svm_rbf,rf,knn")
    ap.add_argument("--no_ablation", action="store_true")
    ap.add_argument("--ablation_only", action="store_true", help="run only the feature-group variants of svm_rbf and rf")
    args = ap.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    n_classes = len(cfg["data"]["classes"])
    tv = domain_table(cfg, "trainval")
    folds = tv["fold"].to_numpy()
    models = make_models(cfg["layer1"]["class_weight"], cfg["seed"])
    model_dir = ensure_dir(Path(cfg["paths"]["models"]) / "classical")
    res_dir = ensure_dir(cfg["paths"]["results"])
    eval_domains = ["pool", "brightness-3", "gaussian_blur-3"] + [d for d in cfg["natural_domains"] if feature_path(cfg, d).exists()]

    runs = [] if args.ablation_only else [(m, tuple(GROUPS)) for m in args.models.split(",") if m]
    if not args.no_ablation:
        for m in [x for x in ("svm_rbf", "rf") if x in args.models.split(",") or args.ablation_only]:
            runs += [(m, ("color",)), (m, ("color", "texture"))]

    rows, fold_rows = [], []
    for name, groups in runs:
        X, y6, _ = load_features(cfg, "trainval", groups)
        base, grid = models[name]
        model, params, fold_scores, train_time, total = fit_one(name, base, grid, X, y6, folds, cfg)
        tag = name if groups == tuple(GROUPS) else f"{name}[{'+'.join(groups)}]"
        row = {"model": tag, "params": str(params), "cv_macro_f1_mean": np.mean(fold_scores), "cv_macro_f1_std": np.std(fold_scores, ddof=1), "train_time_s": train_time, "search_time_s": total}
        for d in eval_domains:
            Xd, yd6, ydb = load_features(cfg, d, groups)
            probs = full_proba(model, Xd, n_classes)
            s = summarize(probs, yd6, ydb)
            for k, v in s.items():
                row[f"{d}:{k}"] = v
            if d == "pool":
                row["pool:cost_weighted_error"] = cost_weighted_error(ydb, (probs.argmax(1) != 0).astype(int))
        row["size_mb"] = len(pickle.dumps(model)) / 1e6
        if name != "majority":
            row["cpu_ms_per_tuber"] = latency_ms(cfg, model, groups)
            joblib.dump(model, model_dir / f"{tag}.joblib")
        rows.append(row)
        fold_rows += [{"model": tag, "fold": i, "macro_f1": s} for i, s in enumerate(fold_scores)]
        log(f"{tag}: CV macro-F1 {row['cv_macro_f1_mean']:.3f} +- {row['cv_macro_f1_std']:.3f} | pool macro-F1 {row['pool:macro_f1']:.3f} | {params}")

    out, folds_df = pd.DataFrame(rows), pd.DataFrame(fold_rows)
    for df_new, fname in ((out, "layer1_classical.csv"), (folds_df, "layer1_classical_folds.csv")):
        p = res_dir / fname
        if p.exists():  # merge: re-running some models keeps the others
            old = pd.read_csv(p)
            df_new = pd.concat([old[~old["model"].isin(df_new["model"])], df_new], ignore_index=True)
        df_new.to_csv(p, index=False)
        if fname == "layer1_classical.csv":
            out = df_new
    cand = out[out["model"] != "majority"]  # every model x feature-group variant
    best = cand.sort_values("cv_macro_f1_mean", ascending=False).iloc[0]["model"]  # chosen on CV, never on pool
    (res_dir / "best_classical.txt").write_text(best)
    log(f"best classical model by CV macro-F1: {best}")


if __name__ == "__main__":
    main()
