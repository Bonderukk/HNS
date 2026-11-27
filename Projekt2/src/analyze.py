"""Analýza datasetu a vyhodnotenie všetkých behov: tabuľky, grafy, kontingenčné tabuľky, ROC, Grad-CAM,
štatistické porovnanie najlepšieho dvojtriedneho a jednotriedneho modelu. Výstupy idú do results/.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.metrics import roc_curve

from common import (ALL_MODELS, NAMES, ONE_CLASS, RES, RUNS, SEEDS, TWO_CLASS, load_ecg, split)
from models import NETS

RES.mkdir(exist_ok=True)
METRICS = ["accuracy", "precision", "recall", "specificity", "f1", "auc"]
MNAMES = {"accuracy": "Úspešnosť", "precision": "Presnosť", "recall": "Senzitivita",
          "specificity": "Špecificita", "f1": "F1", "auc": "AUC"}
COLORS = {"SVM": "#2a78d6", "MLP": "#eb6834", "CNN1D": "#1baf7a", "LSTM": "#6250d6",
          "Autoencoder": "#eda100", "OCSVM": "#e87ba4", "IsolationForest": "#7a7873"}
C_NORM, C_ANOM = "#2a78d6", "#d64545"
INK, INK2, GRID, SURF = "#1d2433", "#52514e", "#e4e2dc", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "font.size": 12,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "text.color": INK, "axes.titlesize": 13, "axes.titleweight": "bold",
    "legend.frameon": False, "lines.linewidth": 1.8, "savefig.dpi": 150, "savefig.bbox": "tight",
})
X, Y = load_ecg()
T = np.arange(X.shape[1])


def to_md(t):
    """Jednoduchá markdown tabuľka (bez závislosti na balíku tabulate)."""
    cols = [""] + list(t.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join([str(i)] + [str(v) for v in r]) + " |" for i, r in zip(t.index, t.values)]
    return "\n".join(lines) + "\n"


def save(fig, name):
    fig.savefig(RES / name)
    plt.close(fig)


# ---------------------------------------------------------------- 1. analýza datasetu
def dataset_analysis():
    n_a, n_n = int(Y.sum()), int((Y == 0).sum())
    tr, va, te = split(Y, SEEDS[0])
    info = {"n": len(Y), "length": X.shape[1], "normal": n_n, "anomaly": n_a,
            "split": {k: {"n": len(i), "anomaly": int(Y[i].sum())} for k, i in
                      [("train", tr), ("val", va), ("test", te)]},
            "missing": int(np.isnan(X).sum()), "duplicates": int(pd.DataFrame(X).duplicated().sum()),
            "row_mean_abs_max": float(np.abs(X.mean(1)).max()), "row_std_mean": float(X.std(1).mean())}
    (RES / "dataset.json").write_text(json.dumps(info, indent=2))

    fig, ax = plt.subplots(1, 3, figsize=(17, 4.3), gridspec_kw={"width_ratios": [1, 2.2, 2.2]})
    b = ax[0].bar(["Normálny", "Anomália"], [n_n, n_a], color=[C_NORM, C_ANOM], width=0.6)
    ax[0].bar_label(b, [f"{n_n}\n({n_n / len(Y):.1%})", f"{n_a}\n({n_a / len(Y):.1%})"], padding=3)
    ax[0].set_ylim(0, n_n * 1.25)
    ax[0].set_title("Počet úderov v triedach")
    rng = np.random.default_rng(0)
    for cls, col, lab in [(0, C_NORM, "Normálny"), (1, C_ANOM, "Anomália")]:
        for i in rng.choice(np.where(Y == cls)[0], 4, replace=False):
            ax[1].plot(T, X[i], color=col, alpha=0.55, lw=1.2, label=lab)
            lab = None
        m, s = X[Y == cls].mean(0), X[Y == cls].std(0)
        ax[2].plot(T, m, color=col, label=f"{'Normálny' if cls == 0 else 'Anomália'} (priemer ± σ)")
        ax[2].fill_between(T, m - s, m + s, color=col, alpha=0.15, lw=0)
    ax[1].set_title("Príklady úderov")
    ax[2].set_title("Priemerný priebeh triedy")
    for a in ax[1:]:
        a.set_xlabel("vzorka (0–139)")
        a.legend(loc="lower right", fontsize=10)
    save(fig, "dataset_overview.png")

    # PCA projekcia – ukáže, nakoľko sú triedy oddeliteľné
    Z = PCA(2, random_state=0).fit(X).transform(X)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for cls, col, lab in [(0, C_NORM, "Normálny"), (1, C_ANOM, "Anomália")]:
        ax.scatter(*Z[Y == cls].T, s=5, alpha=0.4, color=col, label=lab)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("PCA projekcia úderov")
    ax.legend(markerscale=4)
    save(fig, "dataset_pca.png")
    return info


# ---------------------------------------------------------------- 2. súhrnné výsledky
def load_runs():
    rows = [json.loads((RUNS / f"{m}_s{s}.json").read_text()) for m in ALL_MODELS for s in SEEDS]
    df = pd.DataFrame(rows)
    keep = ["model", "seed"] + METRICS + ["tn", "fp", "fn", "tp", "time_s", "thr", "params", "n_params",
                                           "n_sv", "epochs", "best_epoch"] + \
           [c for c in df.columns if c.startswith("p95_")]
    df = df[[c for c in keep if c in df.columns]]
    df.to_csv(RES / "runs.csv", index=False)
    return df


def summary(df):
    g = df.groupby("model", sort=False)
    s = pd.DataFrame({f"{m}_mean": g[m].mean() for m in METRICS + ["time_s"]})
    for m in METRICS:
        s[f"{m}_std"] = g[m].std()
    s["type"] = ["dvojtriedny" if i in TWO_CLASS else "jednotriedny" for i in s.index]
    s.to_csv(RES / "summary.csv")
    # tabuľka v čitateľnom tvare (priemer ± smerodajná odchýlka, v %)
    t = pd.DataFrame({MNAMES[m]: [f"{100 * s.loc[i, f'{m}_mean']:.2f} ± {100 * s.loc[i, f'{m}_std']:.2f}"
                                  for i in s.index] for m in METRICS}, index=[NAMES[i] for i in s.index])
    t["Typ"] = s["type"].values
    t["Čas učenia [s]"] = [f"{v:.1f}" for v in s["time_s_mean"]]
    t.to_csv(RES / "summary_table.csv")
    (RES / "summary_table.md").write_text(to_md(t))
    print(t.to_string())

    # variant jednotriednych modelov s prahom z 95. percentilu normálnych úderov
    p = df[df.model.isin(ONE_CLASS)].groupby("model", sort=False)
    t2 = pd.DataFrame({MNAMES[m]: [f"{100 * p[f'p95_{m}'].mean()[i]:.2f} ± {100 * p[f'p95_{m}'].std()[i]:.2f}"
                                   for i in p.groups] for m in METRICS[:5]},
                      index=[NAMES[i] for i in p.groups])
    (RES / "oneclass_p95_table.md").write_text(to_md(t2))
    print("\nJednotriedne modely, prah = 95. percentil normálnych validačných úderov:\n", t2.to_string())
    return s


def comparison_plot(s):
    ms = ["accuracy", "precision", "recall", "specificity", "f1"]
    fig, ax = plt.subplots(figsize=(15, 5))
    w = 0.115
    x = np.arange(len(ms))
    for k, mdl in enumerate(ALL_MODELS):
        means = [100 * s.loc[mdl, f"{m}_mean"] for m in ms]
        stds = [100 * s.loc[mdl, f"{m}_std"] for m in ms]
        ax.bar(x + (k - 3) * w, means, w * 0.92, yerr=stds, capsize=2, color=COLORS[mdl], label=NAMES[mdl],
               error_kw={"elinewidth": 1, "ecolor": INK2})
    ax.set_xticks(x, [MNAMES[m] for m in ms])
    ax.set_ylim(85, 100.5)
    ax.set_ylabel("%  (priemer ± σ z 5 behov)")
    ax.set_title("Porovnanie modelov na testovacích dátach")
    ax.legend(ncol=7, loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=10)
    save(fig, "model_comparison.png")

    # rozptyl úspešnosti cez 5 behov
    df = pd.read_csv(RES / "runs.csv")
    fig, ax = plt.subplots(figsize=(11, 4.2))
    for k, mdl in enumerate(ALL_MODELS):
        v = 100 * df[df.model == mdl].accuracy.values
        ax.scatter(np.full(len(v), k) + np.linspace(-0.12, 0.12, len(v)), v, color=COLORS[mdl], s=30, zorder=3)
        ax.hlines(v.mean(), k - 0.3, k + 0.3, color=INK, lw=2)
    ax.axvline(3.5, color=INK2, ls="--", lw=1)
    ax.text(1.5, 93.2, "dvojtriedne", ha="center", color=INK2)
    ax.text(5, 93.2, "jednotriedne", ha="center", color=INK2)
    ax.set_xticks(range(len(ALL_MODELS)), [NAMES[m] for m in ALL_MODELS])
    ax.set_ylabel("Úspešnosť [%]")
    ax.set_title("Úspešnosť v jednotlivých behoch (čiara = priemer)")
    save(fig, "accuracy_runs.png")


# ---------------------------------------------------------------- 3. kontingenčné tabuľky a ROC
def confusion_plots(df):
    fig, axs = plt.subplots(2, 4, figsize=(17, 8.4))
    for ax, mdl in zip(axs.flat, ALL_MODELS):
        d = df[df.model == mdl]
        cm = np.array([[d.tn.sum(), d.fp.sum()], [d.fn.sum(), d.tp.sum()]])
        rel = cm / cm.sum(1, keepdims=True)
        ax.imshow(rel, cmap="Blues", vmin=0, vmax=1)
        ax.grid(False)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]}\n({rel[i, j]:.1%})", ha="center", va="center", fontsize=12,
                        color="white" if rel[i, j] > 0.5 else INK)
        ax.set_xticks([0, 1], ["Normálny", "Anomália"])
        ax.set_yticks([0, 1], ["Normálny", "Anomália"])
        ax.set_xlabel("Predikcia")
        ax.set_ylabel("Skutočnosť")
        ax.set_title(NAMES[mdl])
    ax = axs.flat[-1]
    ax.axis("off")
    ax.text(0.05, 0.5, "Súčet cez 5 behov\n(5 × 750 testovacích úderov)\n\n"
            "v zátvorke: podiel z riadku\n(senzitivita / špecificita)", fontsize=12, color=INK2, va="center")
    fig.suptitle("Kontingenčné tabuľky na testovacích dátach", fontweight="bold", fontsize=15)
    fig.tight_layout()
    save(fig, "confusion_matrices.png")

    # samostatné tabuľky pre každý model (beh seed 1)
    for mdl in ALL_MODELS:
        r = df[(df.model == mdl) & (df.seed == SEEDS[0])].iloc[0]
        cm = np.array([[r.tn, r.fp], [r.fn, r.tp]])
        fig, ax = plt.subplots(figsize=(4.2, 3.8))
        ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
        ax.grid(False)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=15,
                        color="white" if cm[i, j] / cm[i].sum() > 0.5 else INK)
        ax.set_xticks([0, 1], ["Normálny", "Anomália"])
        ax.set_yticks([0, 1], ["Normálny", "Anomália"])
        ax.set_xlabel("Predikcia")
        ax.set_ylabel("Skutočnosť")
        ax.set_title(f"{NAMES[mdl]} (beh 1)")
        save(fig, f"cm_{mdl}.png")


def roc_plot():
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.2))
    for ax, group, title in [(axs[0], TWO_CLASS, "Dvojtriedne modely"), (axs[1], ONE_CLASS, "Jednotriedne modely")]:
        for mdl in group:
            ys, ss = [], []
            for s in SEEDS:  # ROC zo spojených testovacích skóre všetkých 5 behov
                d = np.load(RUNS / f"{mdl}_s{s}.npz")
                sc = d["score_test"]
                ss.append((sc - sc.mean()) / sc.std())  # normovanie, aby sa dali skóre z behov spojiť
                ys.append(Y[d["test_idx"]])
            fpr, tpr, _ = roc_curve(np.concatenate(ys), np.concatenate(ss))
            auc = pd.read_csv(RES / "summary.csv", index_col=0).loc[mdl, "auc_mean"]
            ax.plot(fpr, tpr, color=COLORS[mdl], label=f"{NAMES[mdl]} (AUC {auc:.4f})")
        ax.plot([0, 1], [0, 1], color=GRID, ls="--")
        ax.set_xlabel("1 − špecificita")
        ax.set_ylabel("Senzitivita")
        ax.set_title(title)
        ax.legend(loc="lower right")
        ins = ax.inset_axes([0.32, 0.42, 0.42, 0.38])
        for line in ax.get_lines()[:-1]:
            ins.plot(*line.get_data(), color=line.get_color())
        ins.set_xlim(0, 0.15)
        ins.set_ylim(0.85, 1.0)
        ins.tick_params(labelsize=8)
    save(fig, "roc_curves.png")


# ---------------------------------------------------------------- 4. priebehy učenia, autoenkóder, skóre
def histories():
    nets = ["MLP", "CNN1D", "LSTM", "Autoencoder"]
    fig, axs = plt.subplots(2, 4, figsize=(18, 7.5))
    for k, mdl in enumerate(nets):
        for s in SEEDS:
            h = json.loads((RUNS / f"{mdl}_s{s}_hist.json").read_text())
            lab = f"beh {s}"
            axs[0, k].plot(h["loss"], color=COLORS[mdl], alpha=0.35, lw=1)
            axs[0, k].plot(h["val_loss"], color=INK, alpha=0.6, lw=1, label=lab if s == 1 else None)
            if mdl != "Autoencoder":
                axs[1, k].plot(100 * np.array(h["acc"]), color=COLORS[mdl], alpha=0.35, lw=1)
                axs[1, k].plot(100 * np.array(h["val_acc"]), color=INK, alpha=0.6, lw=1)
        axs[0, k].set_title(NAMES[mdl])
        axs[0, k].set_ylabel("strata (MAE)" if mdl == "Autoencoder" else "strata (CE)")
        axs[0, k].set_yscale("log")
        axs[0, k].plot([], [], color=COLORS[mdl], label="trénovacia")
        axs[0, k].plot([], [], color=INK, label="validačná")
        axs[0, k].legend(handles=axs[0, k].get_lines()[-2:])
        axs[1, k].set_xlabel("epocha")
        if mdl != "Autoencoder":
            axs[1, k].set_ylabel("úspešnosť [%]")
            axs[1, k].set_ylim(90, 100.5)
    # pre autoenkóder: histogram chyby rekonštrukcie (beh 1)
    ax = axs[1, 3]
    d = np.load(RUNS / f"Autoencoder_s{SEEDS[0]}.npz")
    yt, sc = Y[d["test_idx"]], d["score_test"]
    bins = np.linspace(0, np.percentile(sc, 99.5), 50)
    ax.hist(sc[yt == 0], bins, color=C_NORM, alpha=0.6, label="normálny")
    ax.hist(sc[yt == 1], bins, color=C_ANOM, alpha=0.6, label="anomália")
    ax.axvline(float(d["thr"]), color=INK, ls="--", label="prah")
    ax.set_xlabel("chyba rekonštrukcie (MAE)")
    ax.set_title("AE – chyba rekonštrukcie (test, beh 1)", fontsize=11)
    ax.legend()
    fig.suptitle("Priebeh učenia neurónových sietí (5 behov, early stopping)", fontweight="bold", fontsize=15)
    fig.tight_layout()
    save(fig, "training_history.png")


def load_net(mdl, seed):
    ck = torch.load(RUNS / f"{mdl}_s{seed}.pt", weights_only=False)
    m = NETS[mdl]()
    m.load_state_dict(ck["state"])
    return m.eval(), ck


def ae_reconstructions():
    model, ck = load_net("Autoencoder", SEEDS[0])
    d = np.load(RUNS / f"Autoencoder_s{SEEDS[0]}.npz")
    te, sc = d["test_idx"], d["score_test"]
    fig, axs = plt.subplots(2, 3, figsize=(16, 6.5), sharey=True)
    rng = np.random.default_rng(3)
    for r, cls in enumerate([0, 1]):
        for c, i in enumerate(rng.choice(np.where(Y[te] == cls)[0], 3, replace=False)):
            x = (X[te[i]] - ck["mean"]) / ck["scale"]
            with torch.no_grad():
                xr = model(torch.tensor(x[None], dtype=torch.float32))[0].numpy()
            ax = axs[r, c]
            ax.plot(T, x, color=C_NORM if cls == 0 else C_ANOM, label="vstup")
            ax.plot(T, xr, color=INK, ls="--", label="rekonštrukcia")
            ax.fill_between(T, x, xr, color=C_ANOM, alpha=0.15, lw=0)
            verdict = "anomália" if sc[i] > ck["thr"] else "normálny"
            ax.set_title(f"{'Normálny' if cls == 0 else 'Anomália'} – MAE {sc[i]:.3f} → {verdict}", fontsize=11)
            if c == 0:
                ax.legend(loc="lower left", fontsize=9)
    fig.suptitle(f"Autoenkóder: rekonštrukcia testovacích úderov (prah MAE = {float(ck['thr']):.3f})",
                 fontweight="bold", fontsize=14)
    fig.tight_layout()
    save(fig, "ae_reconstruction.png")


def oneclass_scores():
    fig, axs = plt.subplots(1, 3, figsize=(17, 4.2))
    for ax, mdl in zip(axs, ONE_CLASS):
        d = np.load(RUNS / f"{mdl}_s{SEEDS[0]}.npz")
        yt, sc = Y[d["test_idx"]], d["score_test"]
        lo, hi = np.percentile(sc, [0.5, 99.5])
        bins = np.linspace(lo, hi, 50)
        ax.hist(sc[yt == 0], bins, color=C_NORM, alpha=0.6, label="normálny")
        ax.hist(sc[yt == 1], bins, color=C_ANOM, alpha=0.6, label="anomália")
        ax.axvline(float(d["thr"]), color=INK, ls="--", label="prah (Youden)")
        ax.axvline(float(d["thr_p95"]), color=INK2, ls=":", label="prah (p95 normál.)")
        ax.set_title(NAMES[mdl])
        ax.set_xlabel("skóre anomálie")
        ax.legend(fontsize=9)
    fig.suptitle("Rozdelenie skóre anomálie jednotriednych modelov (test, beh 1)", fontweight="bold", fontsize=14)
    fig.tight_layout()
    save(fig, "oneclass_scores.png")


# ---------------------------------------------------------------- 5. Grad-CAM pre 1D-CNN
def gradcam_1d(model, x, cls):
    """Grad-CAM pre 1D signál: váhy kanálov = priemer gradientu cez čas, mapa = ReLU(sum w_k * A_k)."""
    acts = {}
    layer = model.features[-1]
    h1 = layer.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: acts.__setitem__("g", go[0]))
    xt = torch.tensor(x[None], dtype=torch.float32, requires_grad=True)
    out = model(xt)
    model.zero_grad()
    out[0, cls].backward()
    h1.remove()
    h2.remove()
    w = acts["g"].mean(2, keepdim=True)
    cam = torch.relu((w * acts["a"]).sum(1))[0].detach().numpy()
    cam = np.interp(np.linspace(0, len(cam) - 1, len(x)), np.arange(len(cam)), cam)
    prob = torch.softmax(out, 1)[0].detach().numpy()
    return cam / (cam.max() + 1e-8), prob


def gradcam_plot():
    # beh s chybami, aby boli k dispozícii aj zlé klasifikácie
    df = pd.read_csv(RES / "runs.csv")
    d_c = df[df.model == "CNN1D"]
    seed = int(d_c.loc[(d_c.fp + d_c.fn).idxmax(), "seed"])
    model, ck = load_net("CNN1D", seed)
    d = np.load(RUNS / f"CNN1D_s{seed}.npz")
    te, pred = d["test_idx"], d["pred"]
    yt = Y[te]
    groups = [("Správne: normálny", np.where((yt == 0) & (pred == 0))[0]),
              ("Správne: anomália", np.where((yt == 1) & (pred == 1))[0]),
              ("Chyba: anomália → normálny", np.where((yt == 1) & (pred == 0))[0]),
              ("Chyba: normálny → anomália", np.where((yt == 0) & (pred == 1))[0])]
    groups = [(t, g) for t, g in groups if len(g)]
    rng = np.random.default_rng(1)
    ncol = 3
    fig, axs = plt.subplots(len(groups), ncol, figsize=(17, 3.1 * len(groups)), squeeze=False)
    for r, (title, g) in enumerate(groups):
        pick = rng.choice(g, min(ncol, len(g)), replace=False)
        for c in range(ncol):
            ax = axs[r, c]
            if c >= len(pick):
                ax.axis("off")
                continue
            i = pick[c]
            x = ((X[te[i]] - ck["mean"]) / ck["scale"]).astype(np.float32)
            cam, prob = gradcam_1d(model, x, int(pred[i]))
            lo, hi = x.min() - 0.3, x.max() + 0.3
            ax.imshow(cam[None], aspect="auto", cmap="Reds", alpha=0.75, extent=[0, len(x) - 1, lo, hi],
                      vmin=0, vmax=1)
            ax.plot(T, x, color=C_ANOM if yt[i] else C_NORM, lw=1.6)
            ax.set_ylim(lo, hi)
            ax.grid(False)
            ax.set_title(f"{title}  (P(anomália) = {prob[1]:.2f})", fontsize=10.5)
    fig.suptitle(f"Grad-CAM 1D-CNN (beh {seed}): červená = časť úderu, ktorá rozhodla o predikcii",
                 fontweight="bold", fontsize=14)
    fig.tight_layout()
    save(fig, "gradcam_cnn1d.png")

    # priemerná Grad-CAM mapa pre triedy (správne klasifikované)
    fig, ax = plt.subplots(figsize=(11, 4))
    for cls, col, lab in [(0, C_NORM, "normálny"), (1, C_ANOM, "anomália")]:
        idx = np.where((yt == cls) & (pred == cls))[0]
        cams = [gradcam_1d(model, ((X[te[i]] - ck["mean"]) / ck["scale"]).astype(np.float32), cls)[0]
                for i in idx]
        ax.plot(T, np.mean(cams, 0), color=col, label=f"Grad-CAM pre triedu {lab}")
    ax2 = ax.twinx()
    for cls, col in [(0, C_NORM), (1, C_ANOM)]:
        ax2.plot(T, X[Y == cls].mean(0), color=col, ls=":", lw=1.2)
    ax2.set_ylabel("priemerný úder (bodkovane)")
    ax2.grid(False)
    ax.set_xlabel("vzorka")
    ax.set_ylabel("priemerná dôležitosť")
    ax.set_title("Priemerná Grad-CAM mapa 1D-CNN na testovacích dátach")
    ax.legend(loc="upper center")
    save(fig, "gradcam_mean.png")


# ---------------------------------------------------------------- 6. najlepší dvojtriedny vs jednotriedny
def best_vs_best(df, s):
    b2 = s.loc[TWO_CLASS, "accuracy_mean"].idxmax()
    b1 = s.loc[ONE_CLASS, "accuracy_mean"].idxmax()
    a = df[df.model == b2].sort_values("seed")
    b = df[df.model == b1].sort_values("seed")
    res = {"best_two_class": b2, "best_one_class": b1, "tests": {}}
    for m in METRICS:
        diff = a[m].values - b[m].values
        t = stats.ttest_rel(a[m].values, b[m].values)
        res["tests"][m] = {"two_class_mean": a[m].mean(), "one_class_mean": b[m].mean(),
                           "diff_mean": diff.mean(), "t": float(t.statistic), "p_ttest": float(t.pvalue)}
    # McNemar na spojených testovacích predikciách (rovnaké testovacie údery v každom behu)
    n01 = n10 = 0
    for sd in SEEDS:
        pa, pb = np.load(RUNS / f"{b2}_s{sd}.npz"), np.load(RUNS / f"{b1}_s{sd}.npz")
        yt = Y[pa["test_idx"]]
        ca, cb = pa["pred"] == yt, pb["pred"] == yt
        n01 += int((ca & ~cb).sum())
        n10 += int((~ca & cb).sum())
    chi2 = (abs(n01 - n10) - 1) ** 2 / (n01 + n10)
    res["mcnemar"] = {"only_two_class_correct": n01, "only_one_class_correct": n10, "chi2": chi2,
                      "p": float(stats.chi2.sf(chi2, 1))}
    # porovnanie všetkých dvojtriednych modelov medzi sebou (párový t-test na úspešnosti)
    pair = {}
    for i, m1 in enumerate(TWO_CLASS):
        for m2 in TWO_CLASS[i + 1:]:
            p = stats.ttest_rel(df[df.model == m1].sort_values("seed").accuracy.values,
                                df[df.model == m2].sort_values("seed").accuracy.values).pvalue
            pair[f"{m1} vs {m2}"] = float(p)
    res["two_class_pairwise_acc_p"] = pair
    (RES / "best_comparison.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))

    ms = ["accuracy", "precision", "recall", "specificity", "f1", "auc"]
    fig, ax = plt.subplots(figsize=(11, 4.5))
    x = np.arange(len(ms))
    for k, (mdl, lab) in enumerate([(b2, "dvojtriedny"), (b1, "jednotriedny")]):
        d = df[df.model == mdl]
        bars = ax.bar(x + (k - 0.5) * 0.36, [100 * d[m].mean() for m in ms], 0.34,
                      yerr=[100 * d[m].std() for m in ms], capsize=3, color=COLORS[mdl],
                      label=f"{NAMES[mdl]} ({lab})")
        ax.bar_label(bars, [f"{100 * d[m].mean():.1f}" for m in ms], padding=4, fontsize=9.5)
    for i, m in enumerate(ms):
        p = res["tests"][m]["p_ttest"]
        ax.text(i, 101.6, f"p = {p:.3f}" if p >= 0.001 else "p < 0.001", ha="center", fontsize=9.5, color=INK2)
    ax.set_xticks(x, [MNAMES[m] for m in ms])
    ax.set_ylim(88, 102.5)
    ax.set_ylabel("%")
    ax.set_title("Najlepší dvojtriedny vs. najlepší jednotriedny model (párový t-test, 5 behov)", pad=22)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    save(fig, "best_two_vs_one.png")
    return res


if __name__ == "__main__":
    dataset_analysis()
    df = load_runs()
    s = summary(df)
    comparison_plot(s)
    confusion_plots(df)
    roc_plot()
    histories()
    ae_reconstructions()
    oneclass_scores()
    gradcam_plot()
    best_vs_best(df, s)
