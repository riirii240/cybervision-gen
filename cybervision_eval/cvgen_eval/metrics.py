"""Métriques de classification et agrégation sur plusieurs graines."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)


def evaluate(y_true, y_pred, labels, targets) -> dict:
    """Toutes les métriques d'une prédiction (une partition, un modèle, une graine)."""
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    per = {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
           for i, c in enumerate(labels)}
    attacks = [c for c in labels if c != "BENIGN"]
    return {
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "macro_f1_attacks": float(np.mean([per[c]["f1"] for c in attacks])),
        "macro_f1_targets": float(np.mean([per[c]["f1"] for c in targets if c in per])),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "benign_false_alarm_rate": float(1 - per["BENIGN"]["recall"]) if "BENIGN" in per else None,
        "per_class": per,
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def flatten(runs: list[dict], targets) -> pd.DataFrame:
    """Une ligne par (classifieur, scénario, graine, partition) avec les métriques principales."""
    rows = []
    for r in runs:
        m = r["metrics"]
        row = {k: r[k] for k in ("clf", "scenario", "seed", "split")}
        row.update({k: m[k] for k in ("macro_f1", "macro_f1_attacks", "macro_f1_targets",
                                       "balanced_accuracy", "benign_false_alarm_rate")})
        for c in targets:
            if c in m["per_class"]:
                for k in ("precision", "recall", "f1"):
                    row[f"{c}|{k}"] = m["per_class"][c][k]
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame, split: str):
    """Moyenne et écart-type sur les graines, par (classifieur, scénario)."""
    d = df[df["split"] == split].drop(columns=["seed", "split"])
    g = d.groupby(["clf", "scenario"], sort=False)
    return g.mean(numeric_only=True), g.std(numeric_only=True).fillna(0)


def paired_delta(df: pd.DataFrame, split: str, metric: str, ref: str = "real") -> pd.DataFrame:
    """Différence avec le réel seul, graine par graine (comparaison appariée)."""
    d = df[df["split"] == split]
    out = []
    for clf, g in d.groupby("clf"):
        base = g[g["scenario"] == ref].set_index("seed")[metric]
        for sc, h in g.groupby("scenario", sort=False):
            if sc == ref:
                continue
            delta = (h.set_index("seed")[metric] - base).dropna()
            if len(delta) == 0:
                continue
            out.append({"clf": clf, "scenario": sc, "metric": metric,
                        "delta_mean": float(delta.mean()),
                        "delta_std": float(delta.std(ddof=1)) if len(delta) > 1 else 0.0,
                        "n_seeds": int(len(delta)), "wins": int((delta > 0).sum())})
    return pd.DataFrame(out)