"""Deep models on the same splits: CNN from scratch, fine-tuned MobileNetV2, frozen MobileNetV2 embeddings + SVM.

    python -m src.layer1.deep --model mobilenetv2 --seeds 0,1,2,3,4
    python -m src.layer1.deep --model cnn_scratch --seeds 0,1,2,3,4
    python -m src.layer1.deep --model mobilenetv2_noaug --seeds 0,1,2   # augmentation ablation
    python -m src.layer1.deep --model mnv2_emb_svm
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from src.data.domains import domain_table, load_image
from src.layer1.metrics import cost_weighted_error, summarize
from src.utils import ensure_dir, load_config, log, set_seed

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ------------------------------------------------------------------ data
def make_tf(train: bool, augment: bool = True):
    if train and augment:
        return transforms.Compose([
            transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(20),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ])
    return transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


class TuberSet(Dataset):
    """Any domain: train / val / trainval / calib / pool, a corruption such as 'jpeg-2', or a natural domain."""

    def __init__(self, cfg, domain, train=False, augment=True):
        self.cfg, self.domain = cfg, domain
        self.df = domain_table(cfg, domain)
        self.tf = make_tf(train, augment)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = load_image(self.cfg, r["path"], self.domain, i)
        return self.tf(img), int(r["label6"]), int(r["binary"])


def loader(cfg, domain, train=False, augment=True, shuffle=False):
    ds = TuberSet(cfg, domain, train=train, augment=augment)
    return DataLoader(ds, batch_size=cfg["layer1"]["deep"]["batch_size"], shuffle=shuffle, num_workers=cfg["layer1"]["deep"]["num_workers"], pin_memory=DEVICE == "cuda")


# ------------------------------------------------------------------ models
class SmallCNN(nn.Module):
    def __init__(self, n_classes: int):
        super().__init__()
        chans = [3, 32, 64, 128, 256]
        blocks = []
        for a, b in zip(chans[:-1], chans[1:]):
            blocks += [nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(inplace=True), nn.Conv2d(b, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(inplace=True), nn.MaxPool2d(2)]
        self.features = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(256, n_classes))

    def embed(self, x):
        return F.adaptive_avg_pool2d(self.features(x), 1).flatten(1)

    def forward(self, x):
        return self.head(self.embed(x))


class MNV2(nn.Module):
    def __init__(self, n_classes: int, pretrained: bool = True):
        super().__init__()
        w = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.mobilenet_v2(weights=w)
        self.features = m.features
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(1280, n_classes))

    def embed(self, x):
        return F.adaptive_avg_pool2d(self.features(x), 1).flatten(1)

    def forward(self, x):
        return self.head(self.embed(x))


def build(name: str, n_classes: int) -> nn.Module:
    return SmallCNN(n_classes) if name == "cnn_scratch" else MNV2(n_classes)


# ------------------------------------------------------------------ train / predict
@torch.no_grad()
def predict(model, dl, want_embed=False):
    model.eval()
    logits, embs, y6, yb = [], [], [], []
    for x, a, b in dl:
        x = x.to(DEVICE, non_blocking=True)
        with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
            e = model.embed(x)
            lo = model.head(e)
        logits.append(lo.float().cpu())
        if want_embed:
            embs.append(e.float().cpu())
        y6.append(a)
        yb.append(b)
    out = {"logits": torch.cat(logits).numpy(), "label6": torch.cat(y6).numpy(), "binary": torch.cat(yb).numpy()}
    if want_embed:
        out["embedding"] = torch.cat(embs).numpy()
    return out


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    lo = torch.tensor(logits, dtype=torch.float32)
    yt = torch.tensor(y)
    t = torch.ones(1, requires_grad=True)
    opt = torch.optim.LBFGS([t], lr=0.05, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(lo / t.clamp(min=0.05), yt)
        loss.backward()
        return loss

    opt.step(closure)
    return float(t.clamp(min=0.05).item())


def softmax(logits, T=1.0):
    z = logits / T
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def train_one(cfg, name: str, seed: int):
    set_seed(seed)
    dcfg = cfg["layer1"]["deep"]
    n_classes = len(cfg["data"]["classes"])
    augment = not name.endswith("_noaug")
    arch = name.replace("_noaug", "")
    tr = TuberSet(cfg, "train", train=True, augment=augment)
    counts = np.bincount(tr.df["label6"], minlength=n_classes)
    weights = torch.tensor(len(tr.df) / (n_classes * np.maximum(counts, 1)), dtype=torch.float32, device=DEVICE)
    g = torch.Generator().manual_seed(seed)
    dl_tr = DataLoader(tr, batch_size=dcfg["batch_size"], shuffle=True, num_workers=dcfg["num_workers"], pin_memory=DEVICE == "cuda", generator=g, drop_last=True)
    dl_va = loader(cfg, "val")
    model = build(arch, n_classes).to(DEVICE)
    scaler = torch.amp.GradScaler(enabled=DEVICE == "cuda")

    def run_epochs(params, lr, max_epochs, patience):
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=dcfg["weight_decay"])
        best_f1, best_state, wait = -1.0, None, 0
        for ep in range(max_epochs):
            model.train()
            for x, y, _ in dl_tr:
                x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
                    loss = F.cross_entropy(model(x), y, weight=weights)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            pv = predict(model, dl_va)
            f1 = f1_score(pv["label6"], pv["logits"].argmax(1), average="macro")
            log(f"  {name} seed {seed} lr {lr:g} epoch {ep + 1}: val macro-F1 {f1:.3f}")
            if f1 > best_f1:
                best_f1, wait = f1, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                wait += 1
                if wait >= patience:
                    break
        model.load_state_dict(best_state)
        return best_f1

    t0 = time.perf_counter()
    if arch == "mobilenetv2":
        for p in model.features.parameters():
            p.requires_grad = False
        run_epochs(model.head.parameters(), dcfg["lr_head"], dcfg["head_epochs"], dcfg["head_epochs"])
        for p in model.features[-5:].parameters():  # top layers only (P1 feedback)
            p.requires_grad = True
        best_f1 = run_epochs([p for p in model.parameters() if p.requires_grad], dcfg["lr_finetune"], dcfg["max_epochs"], dcfg["patience"])
    else:
        best_f1 = run_epochs(model.parameters(), dcfg["lr_head"], dcfg["max_epochs"], dcfg["patience"])
    train_time = time.perf_counter() - t0
    pv = predict(model, dl_va)
    T = fit_temperature(pv["logits"], pv["label6"])
    return model, T, best_f1, train_time


def cpu_latency_ms(model, n=50) -> float:
    m = model.to("cpu").eval()
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        for _ in range(5):
            m(x)
        t0 = time.perf_counter()
        for _ in range(n):
            m(x)
    lat = (time.perf_counter() - t0) / n * 1000
    model.to(DEVICE)
    return lat


def append_row(path: Path, row: dict) -> None:
    """Append one result row, aligning columns with rows already in the file (rows may have different keys)."""
    new = pd.DataFrame([row])
    if path.exists():
        old = pd.read_csv(path)
        key = (old["model"] == row["model"]) & (old["seed"] == row["seed"])
        new = pd.concat([old[~key], new], ignore_index=True)
    new.to_csv(path, index=False)


def eval_domains(cfg):
    return ["pool", "brightness-3", "gaussian_blur-3"] + [d for d, s in cfg["natural_domains"].items() if (Path(cfg["paths"]["splits"]) / f"{s['source']}.csv").exists()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--model", required=True, choices=["mobilenetv2", "cnn_scratch", "mobilenetv2_noaug", "mnv2_emb_svm"])
    ap.add_argument("--seeds", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.model == "mnv2_emb_svm":
        return emb_svm(cfg)
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else cfg["seeds"]
    model_dir = ensure_dir(Path(cfg["paths"]["models"]) / "deep")
    res_path = Path(ensure_dir(cfg["paths"]["results"])) / "layer1_deep.csv"
    for seed in seeds:
        ckpt = model_dir / f"{args.model}_seed{seed}.pt"
        if ckpt.exists():
            log(f"{ckpt.name} exists, skipped (delete it to retrain)")
            continue
        model, T, val_f1, train_time = train_one(cfg, args.model, seed)
        torch.save({"state_dict": model.state_dict(), "T": T, "arch": args.model.replace("_noaug", "")}, ckpt)
        row = {"model": args.model, "seed": seed, "val_macro_f1": val_f1, "temperature": T, "train_time_s": train_time,
               "params_m": sum(p.numel() for p in model.parameters()) / 1e6, "size_mb": ckpt.stat().st_size / 1e6, "cpu_ms_per_tuber": cpu_latency_ms(model)}
        for d in eval_domains(cfg):
            out = predict(model, loader(cfg, d))
            probs = softmax(out["logits"], T)
            for k, v in summarize(probs, out["label6"], out["binary"]).items():
                row[f"{d}:{k}"] = v
            if d == "pool":
                row["pool:ece_uncalibrated"] = summarize(softmax(out["logits"]), out["label6"], out["binary"])["ece"]
                row["pool:cost_weighted_error"] = cost_weighted_error(out["binary"], (probs.argmax(1) != 0).astype(int))
        append_row(res_path, row)
        log(f"{args.model} seed {seed}: pool macro-F1 {row['pool:macro_f1']:.3f}, T={T:.2f}, {train_time / 60:.1f} min")


def emb_svm(cfg):
    """Frozen ImageNet MobileNetV2 embeddings + RBF-SVM, tuned with the same 5 CV folds as the classical models."""
    from sklearn.model_selection import GridSearchCV, PredefinedSplit
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    import joblib

    n_classes = len(cfg["data"]["classes"])
    net = MNV2(n_classes).to(DEVICE)
    emb_dir = ensure_dir(Path(cfg["paths"]["cache"]) / "imagenet_embeddings")

    def emb(domain):
        p = emb_dir / f"{domain}.npz"
        if not p.exists():
            ds = TuberSet(cfg, domain)
            out = predict(net, DataLoader(ds, batch_size=64, num_workers=cfg["layer1"]["deep"]["num_workers"]), want_embed=True)
            np.savez_compressed(p, embedding=out["embedding"], label6=out["label6"], binary=out["binary"])
        z = np.load(p)
        return z["embedding"], z["label6"], z["binary"]

    X, y, _ = emb("trainval")
    folds = domain_table(cfg, "trainval")["fold"].to_numpy()
    pipe = Pipeline([("sc", StandardScaler()), ("clf", SVC(kernel="rbf", class_weight="balanced"))])
    t0 = time.perf_counter()
    gs = GridSearchCV(pipe, {"clf__C": [1, 10, 100]}, scoring="f1_macro", cv=PredefinedSplit(folds), refit=False, n_jobs=-1).fit(X, y)
    scores = [gs.cv_results_[f"split{i}_test_score"][gs.best_index_] for i in range(cfg["data"]["n_folds"])]
    final = pipe.set_params(**gs.best_params_, clf__probability=True).fit(X, y)
    train_time = time.perf_counter() - t0
    joblib.dump(final, ensure_dir(Path(cfg["paths"]["models"]) / "classical") / "mnv2_emb_svm.joblib")
    row = {"model": "mnv2_emb_svm", "seed": -1, "cv_macro_f1_mean": np.mean(scores), "cv_macro_f1_std": np.std(scores, ddof=1), "train_time_s": train_time}
    for d in eval_domains(cfg):
        Xd, y6, yb = emb(d)
        p = np.zeros((len(Xd), n_classes))
        p[:, final.classes_] = final.predict_proba(Xd)
        for k, v in summarize(p, y6, yb).items():
            row[f"{d}:{k}"] = v
    append_row(Path(cfg["paths"]["results"]) / "layer1_deep.csv", row)
    log(f"mnv2_emb_svm: CV macro-F1 {row['cv_macro_f1_mean']:.3f} +- {row['cv_macro_f1_std']:.3f}")


if __name__ == "__main__":
    main()
