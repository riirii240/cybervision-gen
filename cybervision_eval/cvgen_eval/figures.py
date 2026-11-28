"""Graphiques de la Personne 4 (matplotlib uniquement). Une couleur fixe par scénario."""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLORS = {"real": "#6b7280", "real_cw": "#9ca3af", "smote": "#e0a400",
          "gan_A": "#2a6fdb", "gan_B": "#1b9e77", "gan_C": "#d1495b"}
NAMES = {"real": "Réel seul", "real_cw": "Réel + poids", "smote": "Réel + SMOTE",
         "gan_A": "Réel + GAN A", "gan_B": "Réel + GAN B", "gan_C": "Réel + GAN C"}


def _save(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def bar_metric(mean: pd.DataFrame, std: pd.DataFrame, metric: str, title: str, path: str):
    """Une barre par scénario (moyenne ± écart-type des graines), un panneau par classifieur."""
    clfs = list(dict.fromkeys(mean.index.get_level_values(0)))
    fig, axes = plt.subplots(1, len(clfs), figsize=(5.5 * len(clfs), 4), squeeze=False)
    for ax, clf in zip(axes[0], clfs):
        m, s = mean.loc[clf, metric], std.loc[clf, metric]
        x = np.arange(len(m))
        ax.bar(x, m.values, yerr=s.values, capsize=3, color=[COLORS.get(i, "#888") for i in m.index])
        ax.set_xticks(x)
        ax.set_xticklabels([NAMES.get(i, i) for i in m.index], rotation=30, ha="right", fontsize=8)
        lo = max(0, float((m - s).min()) - 0.05)
        ax.set_ylim(lo, min(1.0, float((m + s).max()) + 0.02))
        for xi, v in zip(x, m.values):
            ax.text(xi, v, f"{v:.3f}", ha="center", va="bottom", fontsize=7)
        ax.set_title(clf.upper(), fontsize=10)
    fig.suptitle(title, fontsize=11)
    return _save(fig, path)


def target_recall_precision(mean: pd.DataFrame, targets, clf: str, path: str):
    """Rappel, précision et F1 des classes rares, pour chaque scénario."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, k in zip(axes, ("recall", "precision", "f1")):
        scen = mean.loc[clf].index
        width = 0.8 / len(scen)
        for i, sc in enumerate(scen):
            vals = [mean.loc[(clf, sc), f"{c}|{k}"] for c in targets]
            ax.bar(np.arange(len(targets)) + i * width, vals, width, label=NAMES.get(sc, sc), color=COLORS.get(sc))
        ax.set_xticks(np.arange(len(targets)) + 0.4 - width / 2)
        ax.set_xticklabels(targets, fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.set_title({"recall": "Rappel", "precision": "Précision", "f1": "F1"}[k])
    axes[0].legend(fontsize=7, frameon=False)
    fig.suptitle(f"Classes rares — {clf.upper()} — test réel (moyenne des graines)")
    return _save(fig, path)


def confusion_pair(cm_a, cm_b, labels, title_a, title_b, path):
    """Deux matrices de confusion normalisées par ligne (part de chaque vraie classe)."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    for ax, cm, t in zip(axes, (cm_a, cm_b), (title_a, title_b)):
        cm = np.asarray(cm, dtype=float)
        norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=7)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=7)
        for i in range(len(labels)):
            for j in range(len(labels)):
                if norm[i, j] >= 0.01:
                    ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center", fontsize=6,
                            color="white" if norm[i, j] > 0.5 else "black")
        ax.set_xlabel("classe prédite")
        ax.set_ylabel("classe réelle")
        ax.set_title(t, fontsize=10)
    return _save(fig, path)


def delta_per_class(delta: pd.DataFrame, path: str, title: str):
    """delta : index = classe, colonnes = scénarios, valeurs = F1(scénario) - F1(réel seul)."""
    fig, ax = plt.subplots(figsize=(12, 4))
    width = 0.8 / max(1, delta.shape[1])
    for i, sc in enumerate(delta.columns):
        ax.bar(np.arange(len(delta)) + i * width, delta[sc].values, width, label=NAMES.get(sc, sc), color=COLORS.get(sc))
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(np.arange(len(delta)) + 0.4 - width / 2)
    ax.set_xticklabels(delta.index, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Δ F1 vs réel seul")
    ax.legend(fontsize=7, frameon=False, ncol=3)
    ax.set_title(title)
    return _save(fig, path)


def quality_bars(q: pd.DataFrame, path: str):
    """Violations, Wasserstein et fidélité, par classe rare et par modèle."""
    cols = [c for c in ("violations_%", "wasserstein_moy", "fidélité_%") if c in q.columns]
    fig, axes = plt.subplots(1, len(cols), figsize=(5 * len(cols), 4), squeeze=False)
    for ax, col in zip(axes[0], cols):
        piv = q.pivot_table(index="classe", columns="modèle", values=col)
        piv.plot.bar(ax=ax, rot=0, legend=(col == cols[0]))
        ax.set_title(col)
        ax.set_xlabel("")
    fig.suptitle("Qualité des données synthétiques (classes rares)")
    return _save(fig, path)