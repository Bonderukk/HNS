"""Spoločné funkcie: načítanie ECG5000, rozdelenie 70/15/15 a metriky klasifikácie.

Dataset (Kaggle devavratatripathy/ecg-dataset): 4998 úderov srdca, každý 140 vzoriek,
posledný stĺpec = trieda (1 = normálny úder, 0 = anomália).
V celom projekte je POZITÍVNA trieda = ANOMÁLIA (y = 1), normálny úder = 0.
Senzitivita = podiel zachytených anomálií, špecificita = podiel správne určených normálnych úderov.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

PROJ = Path(__file__).resolve().parent.parent
DATA = PROJ / "data" / "ecg.csv"
RES = PROJ / "results"
RUNS = PROJ / "runs"
SEEDS = [1, 2, 3, 4, 5]  # 5 trénovaní = 5 rôznych náhodných rozdelení + inicializácií

TWO_CLASS = ["SVM", "MLP", "CNN1D", "LSTM"]
ONE_CLASS = ["Autoencoder", "OCSVM", "IsolationForest"]
ALL_MODELS = TWO_CLASS + ONE_CLASS
NAMES = {"SVM": "SVM (RBF)", "MLP": "MLP", "CNN1D": "1D-CNN", "LSTM": "LSTM",
         "Autoencoder": "Autoenkóder", "OCSVM": "One-Class SVM", "IsolationForest": "Isolation Forest"}


def load_ecg():
    """Vráti X (N, 140) float32 a y (N,) s 1 = anomália."""
    d = pd.read_csv(DATA, header=None).values
    X = d[:, :-1].astype(np.float32)
    y = (d[:, -1] == 0).astype(np.int64)  # pôvodne 1 = normal -> otočíme, aby anomália bola pozitívna
    return X, y


def split(y, seed):
    """Stratifikované náhodné rozdelenie 70 % train / 15 % val / 15 % test (indexy)."""
    idx = np.arange(len(y))
    tr, rest = train_test_split(idx, test_size=0.30, stratify=y, random_state=seed)
    va, te = train_test_split(rest, test_size=0.50, stratify=y[rest], random_state=seed)
    return tr, va, te


def youden_threshold(y, score):
    """Prah skóre anomálie, ktorý maximalizuje Youdenov index J = senzitivita + špecificita - 1."""
    fpr, tpr, thr = roc_curve(y, score)
    i = np.argmax(tpr - fpr)
    return float(thr[i])


def metrics(y, pred, score=None):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    acc = (tp + tn) / len(y)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    out = {"accuracy": acc, "precision": prec, "recall": rec, "specificity": spec, "f1": f1,
           "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
    if score is not None:
        out["auc"] = roc_auc_score(y, score)
    return out
