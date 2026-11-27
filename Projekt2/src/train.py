"""Trénovanie všetkých 7 modelov, každý 5-krát (seed 1–5), a vyhodnotenie na testovacích dátach.

Pre každý seed sa vytvorí nové náhodné stratifikované rozdelenie 70/15/15, ktoré je rovnaké pre všetky modely
(modely sa teda porovnávajú na tých istých testovacích dátach v rámci jedného behu).

Dvojtriedne modely (SVM, MLP, 1D-CNN, LSTM) sa učia na normálnych aj anomálnych úderoch.
Jednotriedne modely (autoenkóder, One-Class SVM, Isolation Forest) sa učia LEN na normálnych úderoch z trénovacej
množiny; výstupom je skóre anomálie a prah sa volí na validačnej množine:
  * "youden"  – prah maximalizujúci senzitivitu + špecificitu na validačných dátach (hlavný variant),
  * "p95"     – 95. percentil skóre normálnych validačných úderov (čisto jednotriedny variant, anomálie nepotrebuje).

Spustenie: python src/train.py            (preskočí hotové behy)
"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, OneClassSVM

from common import ALL_MODELS, ONE_CLASS, RUNS, SEEDS, load_ecg, metrics, split, youden_threshold
from models import NETS, n_params

DEV = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS, PATIENCE, BATCH, LR, WD = 200, 20, 64, 1e-3, 1e-4


def seed_all(s):
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def T(a):
    return torch.as_tensor(a, dtype=torch.float32, device=DEV)


def fit_net(name, Xtr, ytr, Xva, yva, seed):
    """Učenie siete s Adam + early stopping na validačnej strate; vráti najlepší model a históriu."""
    seed_all(seed)
    model = NETS[name]().to(DEV)
    ae = name == "Autoencoder"
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=7)
    xtr, xva = T(Xtr), T(Xva)
    if ae:
        lossf, ttr, tva = nn.L1Loss(), xtr, xva
    else:
        lossf = nn.CrossEntropyLoss()
        ttr, tva = torch.as_tensor(ytr, device=DEV), torch.as_tensor(yva, device=DEV)
    hist = {"loss": [], "val_loss": [], "acc": [], "val_acc": []}
    best, best_state, wait = 1e9, None, 0
    g = torch.Generator(device="cpu").manual_seed(seed)
    for ep in range(EPOCHS):
        model.train()
        perm = torch.randperm(len(xtr), generator=g).to(DEV)
        tot, correct = 0.0, 0
        for i in range(0, len(xtr), BATCH):
            b = perm[i:i + BATCH]
            if len(b) < 2:
                continue
            out = model(xtr[b])
            loss = lossf(out, ttr[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
            if not ae:
                correct += (out.argmax(1) == ttr[b]).sum().item()
        model.eval()
        with torch.no_grad():
            out = model(xva)
            vl = lossf(out, tva).item()
            va = (out.argmax(1) == tva).float().mean().item() if not ae else float("nan")
        hist["loss"].append(tot / len(xtr))
        hist["val_loss"].append(vl)
        hist["acc"].append(correct / len(xtr) if not ae else float("nan"))
        hist["val_acc"].append(va)
        sched.step(vl)
        if vl < best - 1e-5:
            best, wait = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    model.load_state_dict(best_state)
    model.eval()
    hist["best_epoch"] = int(np.argmin(hist["val_loss"])) + 1
    return model, hist


@torch.no_grad()
def net_score(name, model, X):
    """Skóre anomálie: pre klasifikátory pravdepodobnosť triedy anomália, pre AE chyba rekonštrukcie (MAE)."""
    x = T(X)
    if name == "Autoencoder":
        return (model(x) - x).abs().mean(1).cpu().numpy()
    return torch.softmax(model(x), 1)[:, 1].cpu().numpy()


def run_model(name, X, y, tr, va, te, seed):
    info = {}
    if name in ONE_CLASS:
        tr = tr[y[tr] == 0]  # jednotriedne modely vidia pri učení iba normálne údery
    scaler = StandardScaler().fit(X[tr])
    Xtr, Xva, Xte = scaler.transform(X[tr]), scaler.transform(X[va]), scaler.transform(X[te])
    ytr, yva = y[tr], y[va]
    model, hist = None, None

    if name == "SVM":
        best = (-1, None)
        for C in [0.1, 1, 10, 100]:
            for gam in ["scale", 0.001, 0.01, 0.1]:
                m = SVC(C=C, gamma=gam, kernel="rbf").fit(Xtr, ytr)
                acc = (m.predict(Xva) == yva).mean()
                if acc > best[0]:
                    best = (acc, m, {"C": C, "gamma": gam})
        _, model, info["params"] = best
        s_va, s_te = model.decision_function(Xva), model.decision_function(Xte)
        info["n_sv"] = int(model.n_support_.sum())
    elif name == "OCSVM":
        best = (-1, None)
        for nu in [0.01, 0.05, 0.1, 0.2]:
            for gam in ["scale", 0.001, 0.003, 0.01]:
                m = OneClassSVM(nu=nu, gamma=gam).fit(Xtr)
                auc = roc_auc_score(yva, -m.decision_function(Xva))
                if auc > best[0]:
                    best = (auc, m, {"nu": nu, "gamma": gam})
        _, model, info["params"] = best
        s_va, s_te = -model.decision_function(Xva), -model.decision_function(Xte)
    elif name == "IsolationForest":
        best = (-1, None)
        for ms in [64, 256, 512]:
            for mf in [0.5, 1.0]:
                m = IsolationForest(n_estimators=300, max_samples=ms, max_features=mf,
                                    random_state=seed, n_jobs=-1).fit(Xtr)
                auc = roc_auc_score(yva, -m.score_samples(Xva))
                if auc > best[0]:
                    best = (auc, m, {"max_samples": ms, "max_features": mf})
        _, model, info["params"] = best
        s_va, s_te = -model.score_samples(Xva), -model.score_samples(Xte)
    else:  # neurónové siete
        if name == "Autoencoder":
            # early stopping na rekonštrukcii normálnych validačných úderov
            nva = va[y[va] == 0]
            model, hist = fit_net(name, Xtr, ytr, scaler.transform(X[nva]), y[nva], seed)
        else:
            model, hist = fit_net(name, Xtr, ytr, Xva, yva, seed)
        info["n_params"] = n_params(model)
        s_va, s_te = net_score(name, model, Xva), net_score(name, model, Xte)

    # prah rozhodovania
    if name in ONE_CLASS:
        thr = youden_threshold(yva, s_va)
        thr_p95 = float(np.percentile(s_va[yva == 0], 95))
    else:
        thr = 0.0 if name == "SVM" else 0.5  # prirodzený prah klasifikátora (SVM: znamienko, siete: argmax)
        thr_p95 = None
    return model, hist, info, s_va, s_te, thr, thr_p95, scaler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=ALL_MODELS)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    RUNS.mkdir(exist_ok=True)
    X, y = load_ecg()
    for seed in SEEDS:
        tr, va, te = split(y, seed)
        for name in args.models:
            f = RUNS / f"{name}_s{seed}.npz"
            if f.exists() and not args.force:
                continue
            t0 = time.time()
            model, hist, info, s_va, s_te, thr, thr_p95, scaler = run_model(name, X, y, tr, va, te, seed)
            dt = time.time() - t0
            pred = (s_te > thr).astype(int) if name in ONE_CLASS or name == "SVM" else (s_te >= thr).astype(int)
            m = metrics(y[te], pred, s_te)
            extra = {}
            if thr_p95 is not None:
                extra = {f"p95_{k}": v for k, v in metrics(y[te], (s_te > thr_p95).astype(int)).items()}
            np.savez(f, test_idx=te, val_idx=va, score_test=s_te, score_val=s_va, pred=pred, thr=thr,
                     thr_p95=np.nan if thr_p95 is None else thr_p95)
            rec = {"model": name, "seed": seed, "time_s": dt, **m, **extra, **info, "thr": thr}
            if hist is not None:
                rec["epochs"] = len(hist["loss"])
                rec["best_epoch"] = hist["best_epoch"]
                (RUNS / f"{name}_s{seed}_hist.json").write_text(json.dumps(hist))
                torch.save({"state": model.state_dict(), "mean": scaler.mean_, "scale": scaler.scale_, "thr": thr},
                           RUNS / f"{name}_s{seed}.pt")
            (RUNS / f"{name}_s{seed}.json").write_text(json.dumps(rec, default=str))
            print(f"seed {seed} {name:16s} acc {m['accuracy']:.4f} prec {m['precision']:.4f} "
                  f"rec {m['recall']:.4f} spec {m['specificity']:.4f} auc {m['auc']:.4f}  ({dt:.1f}s) {info}",
                  flush=True)


if __name__ == "__main__":
    main()
