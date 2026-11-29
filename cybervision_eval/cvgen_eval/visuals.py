"""Figures de présentation (Personne 4) — à lancer APRÈS l'évaluation, sans réentraîner.

    python -m cvgen_eval.visuals --config config.yaml

Lit results/runs.jsonl + les données, et produit dans results/figures/ :
  07_tableau_de_bord.png        F1 rares moyen, scénario × classifieur, verdicts de la règle
  08_variabilite_graines.png    chaque graine = un point : montre la stabilité (RF) ou non (MLP)
  09_delta_heatmap.png          gain/perte de F1 par classe et par scénario, RF et MLP
  10_precision_rappel.png       déplacement précision/rappel de chaque classe rare vs réel seul
  11_confusions_rares_*.png     matrices de confusion zoomées sur les classes rares, par scénario
  12_pca_reel_vs_synthetique.png  où tombent les exemples synthétiques par rapport au réel et à BENIGN
  13_matrices_8x8.png           matrice 8×8 moyenne : réel vs A, B, C (représentation de la fiche)
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import data
from .figures import COLORS, NAMES

SCEN_ORDER = ["real", "real_cw", "smote", "gan_A", "gan_B", "gan_C"]


def _save(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("✅", path)


def _runs(R):
    with open(os.path.join(R, "runs.jsonl"), encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def _verdict(d):
    if len(d) > 1 and (d > 0).all() and d.mean() > 2 * d.std(ddof=1):
        return "▲"
    if len(d) > 1 and (d < 0).all() and -d.mean() > 2 * d.std(ddof=1):
        return "▼"
    return ""


def dashboard(runs, T, F):
    """Heatmap scénario × classifieur du F1 rares moyen (test), avec ▲/▼ = gain/perte nets."""
    df = pd.DataFrame([{"clf": r["clf"], "sc": r["scenario"], "seed": r["seed"],
                        "v": r["metrics"]["macro_f1_targets"]} for r in runs
                       if r["split"] == "test" and r["variant"] == "principale"])
    clfs = list(dict.fromkeys(df.clf))
    scen = [s for s in SCEN_ORDER if s in set(df.sc)]
    M = np.full((len(clfs), len(scen)), np.nan)
    marks = [["" for _ in scen] for _ in clfs]
    for i, c in enumerate(clfs):
        base = df[(df.clf == c) & (df.sc == "real")].set_index("seed").v
        for j, s in enumerate(scen):
            g = df[(df.clf == c) & (df.sc == s)].set_index("seed").v
            if len(g):
                M[i, j] = g.mean()
                if s != "real":
                    marks[i][j] = _verdict((g - base).dropna())
    fig, ax = plt.subplots(figsize=(1.7 * len(scen) + 2, 1.1 * len(clfs) + 1.6))
    im = ax.imshow(M, cmap="viridis", vmin=np.nanmin(M) - 0.02, vmax=np.nanmax(M) + 0.02, aspect="auto")
    for i in range(len(clfs)):
        for j in range(len(scen)):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.3f} {marks[i][j]}", ha="center", va="center",
                        color="white" if M[i, j] < np.nanmean(M) else "black", fontsize=11, fontweight="bold")
    ax.set_xticks(range(len(scen)))
    ax.set_xticklabels([NAMES[s] for s in scen], rotation=20, ha="right")
    ax.set_yticks(range(len(clfs)))
    ax.set_yticklabels([c.upper() for c in clfs])
    fig.colorbar(im, ax=ax, shrink=0.8, label="F1 moyen des classes rares")
    ax.set_title("Tableau de bord — F1 des classes rares sur le test réel (moyenne des graines)\n"
                 "▲ gain net / ▼ perte nette vs réel seul (toutes graines du même signe et > 2 écarts-types)",
                 fontsize=10)
    _save(fig, os.path.join(F, "07_tableau_de_bord.png"))


def seed_spread(runs, F):
    """Une barre = moyenne, chaque point = une graine (test, F1 rares)."""
    df = pd.DataFrame([{"clf": r["clf"], "sc": r["scenario"], "seed": r["seed"],
                        "v": r["metrics"]["macro_f1_targets"]} for r in runs
                       if r["split"] == "test" and r["variant"] == "principale"])
    clfs = list(dict.fromkeys(df.clf))
    fig, axes = plt.subplots(1, len(clfs), figsize=(6.5 * len(clfs), 4.2), sharey=True, squeeze=False)
    for ax, c in zip(axes[0], clfs):
        scen = [s for s in SCEN_ORDER if s in set(df[df.clf == c].sc)]
        for j, s in enumerate(scen):
            v = df[(df.clf == c) & (df.sc == s)].v.to_numpy()
            ax.bar(j, v.mean(), color=COLORS[s], alpha=0.35, width=0.7)
            ax.scatter(np.full(len(v), j) + np.linspace(-0.15, 0.15, len(v)), v, color=COLORS[s],
                       s=45, edgecolor="black", zorder=3)
        base = df[(df.clf == c) & (df.sc == "real")].v.mean()
        ax.axhline(base, ls="--", color="#444", lw=1, label="moyenne réel seul")
        ax.set_xticks(range(len(scen)))
        ax.set_xticklabels([NAMES[s] for s in scen], rotation=25, ha="right", fontsize=9)
        ax.set_title(f"{c.upper()} — chaque point est une graine", fontsize=10)
        ax.legend(fontsize=8, frameon=False)
    axes[0][0].set_ylabel("F1 moyen des classes rares (test)")
    fig.suptitle("Stabilité des résultats selon la graine du classifieur", fontsize=11)
    _save(fig, os.path.join(F, "08_variabilite_graines.png"))


def delta_heatmap(runs, labels, F):
    """ΔF1 (scénario − réel seul) par classe, RF et MLP, palette divergente centrée sur 0."""
    test = [r for r in runs if r["split"] == "test" and r["variant"] == "principale"]
    clfs = list(dict.fromkeys(r["clf"] for r in test))
    mats, scens = [], []
    for c in clfs:
        f1 = {}
        for s in SCEN_ORDER:
            rr = [r for r in test if r["clf"] == c and r["scenario"] == s]
            if rr:
                f1[s] = np.mean([[r["metrics"]["per_class"][l]["f1"] for l in labels] for r in rr], axis=0)
        sc = [s for s in SCEN_ORDER if s in f1 and s != "real"]
        mats.append(np.array([f1[s] - f1["real"] for s in sc]).T)
        scens.append(sc)
    lim = max(np.abs(m).max() for m in mats) or 0.01
    fig, axes = plt.subplots(1, len(clfs), figsize=(4.2 * len(clfs) + 1.5, 0.45 * len(labels) + 1.8), squeeze=False)
    for ax, c, m, sc in zip(axes[0], clfs, mats, scens):
        im = ax.imshow(m, cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                if abs(m[i, j]) >= 0.005:
                    ax.text(j, i, f"{m[i, j]:+.2f}", ha="center", va="center", fontsize=7,
                            color="white" if abs(m[i, j]) > lim * 0.6 else "black")
        ax.set_xticks(range(len(sc)))
        ax.set_xticklabels([NAMES[s].replace("Réel + ", "") for s in sc], rotation=30, ha="right", fontsize=8)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_title(c.upper(), fontsize=10)
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8, label="Δ F1 vs réel seul (bleu = gain, rouge = perte)")
    fig.suptitle("Effet de chaque méthode sur chaque classe (test réel)", fontsize=11)
    _save(fig, os.path.join(F, "09_delta_heatmap.png"))


def precision_recall(runs, T, F):
    """Pour chaque classe rare : flèche du réel seul vers chaque scénario dans le plan précision/rappel."""
    test = [r for r in runs if r["split"] == "test" and r["variant"] == "principale"]
    clfs = list(dict.fromkeys(r["clf"] for r in test))
    fig, axes = plt.subplots(len(clfs), len(T), figsize=(4.4 * len(T), 4.0 * len(clfs)), squeeze=False)
    for i, c in enumerate(clfs):
        for j, t in enumerate(T):
            ax = axes[i][j]
            pts = {}
            for s in SCEN_ORDER:
                rr = [r for r in test if r["clf"] == c and r["scenario"] == s]
                if rr:
                    pts[s] = (np.mean([r["metrics"]["per_class"][t]["recall"] for r in rr]),
                              np.mean([r["metrics"]["per_class"][t]["precision"] for r in rr]))
            for f in (0.2, 0.4, 0.6, 0.8):   # courbes de F1 constant
                x = np.linspace(f / (2 - f) + 1e-3, 1, 100)
                ax.plot(x, f * x / (2 * x - f), color="#ddd", lw=0.8, zorder=0)
                ax.text(1.0, f / (2 - f), f"F1={f}", fontsize=6, color="#aaa", va="bottom", ha="right")
            x0, y0 = pts["real"]
            for s, (x, y) in pts.items():
                if s != "real":
                    ax.annotate("", xy=(x, y), xytext=(x0, y0),
                                arrowprops=dict(arrowstyle="->", color=COLORS[s], lw=1.6))
                ax.scatter(x, y, color=COLORS[s], s=70 if s == "real" else 40, edgecolor="black", zorder=3,
                           label=NAMES[s])
            ax.set_xlim(0, 1.02)
            ax.set_ylim(0, 1.02)
            ax.set_xlabel("rappel (attaques détectées)")
            ax.set_ylabel("précision (alertes justes)")
            ax.set_title(f"{c.upper()} — {t}", fontsize=10)
    axes[0][0].legend(fontsize=7, frameon=False, loc="lower left")
    fig.suptitle("Ce que chaque méthode change pour les classes rares : plus de détections ou moins de fausses alertes ?",
                 fontsize=11)
    fig.tight_layout()
    _save(fig, os.path.join(F, "10_precision_rappel.png"))


def rare_confusions(runs, labels, T, F, clf="rf"):
    """Matrices (classes rares + BENIGN + autres), normalisées par ligne, une par scénario."""
    test = [r for r in runs if r["split"] == "test" and r["variant"] == "principale" and r["clf"] == clf]
    keep = T + ["BENIGN"]
    idx = [labels.index(c) for c in keep]
    others = [i for i in range(len(labels)) if i not in idx]
    scen = [s for s in SCEN_ORDER if any(r["scenario"] == s for r in test)]
    fig, axes = plt.subplots(1, len(scen), figsize=(3.3 * len(scen), 3.6), squeeze=False)
    names = [c.replace("DoS ", "") for c in keep] + ["autres"]
    for ax, s in zip(axes[0], scen):
        cm = np.mean([np.array(r["metrics"]["confusion"]) for r in test if r["scenario"] == s], axis=0)
        rows = cm[[labels.index(c) for c in T]]
        small = np.column_stack([rows[:, idx], rows[:, others].sum(1)])
        norm = small / np.maximum(small.sum(1, keepdims=True), 1)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(norm.shape[0]):
            for j in range(norm.shape[1]):
                ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if norm[i, j] > 0.5 else "black")
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=45, ha="right", fontsize=7)
        ax.set_yticks(range(len(T)))
        ax.set_yticklabels([t.replace("DoS ", "") for t in T], fontsize=8)
        ax.set_title(NAMES[s], fontsize=9, color=COLORS[s], fontweight="bold")
    axes[0][0].set_ylabel("classe réelle")
    fig.suptitle(f"{clf.upper()} — où partent les attaques rares ? (test, part de chaque classe réelle)", fontsize=11)
    fig.tight_layout()
    _save(fig, os.path.join(F, f"11_confusions_rares_{clf}.png"))


def pca_real_vs_synth(cfg, T, F, n=3000, seed=0):
    """PCA ajustée sur le réel normalisé ; superpose BENIGN, la classe réelle et le synthétique A/B/C."""
    from sklearn.decomposition import PCA
    scaler = data.load_scaler(cfg)
    feats = list(scaler.features_)
    tr = data.load_real(cfg, "train", feats)
    synth, _ = data.load_all_synthetic(cfg, cfg["synthetic"]["main_variant"], feats, scaler)
    rng = np.random.default_rng(seed)

    def samp(df, k):
        return df.iloc[rng.choice(len(df), min(k, len(df)), replace=False)]

    ref = pd.concat([samp(tr[tr.label == c], n) for c in ["BENIGN"] + T])
    pca = PCA(2, random_state=seed).fit(scaler.transform(ref[feats]).to_numpy())
    P = lambda df: pca.transform(np.clip(scaler.transform(df[feats]).to_numpy(), -5, 5))
    ben = P(samp(tr[tr.label == "BENIGN"], n))
    models = list(synth)
    fig, axes = plt.subplots(len(T), len(models), figsize=(4.2 * len(models), 3.8 * len(T)), squeeze=False)
    for i, t in enumerate(T):
        real = P(samp(tr[tr.label == t], n))
        for j, m in enumerate(models):
            ax = axes[i][j]
            syn = P(samp(synth[m][synth[m].label == t], n))
            ax.scatter(ben[:, 0], ben[:, 1], s=3, color="#c9c9c9", label="BENIGN réel", alpha=0.6)
            ax.scatter(real[:, 0], real[:, 1], s=5, color="#111", label=f"{t} réel", alpha=0.7)
            ax.scatter(syn[:, 0], syn[:, 1], s=5, color=COLORS[f"gan_{m}"], label=f"{t} GAN {m}", alpha=0.45)
            ax.set_title(f"{t} — GAN {m}", fontsize=10)
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0 and j == 0:
                ax.legend(fontsize=7, frameon=False, markerscale=3)
    fig.suptitle("Projection PCA : les exemples synthétiques recouvrent-ils la vraie classe… ou le trafic normal ?",
                 fontsize=11)
    fig.tight_layout()
    _save(fig, os.path.join(F, "12_pca_reel_vs_synthetique.png"))


def matrices_8x8(cfg, T, F, seed=0):
    """Matrice 8×8 moyenne (espace normalisé) : réel puis A, B, C, pour chaque classe rare."""
    from cvgen_data import MatrixLayout
    scaler = data.load_scaler(cfg)
    feats = list(scaler.features_)
    layout = MatrixLayout.from_json(os.path.join(cfg["paths"]["artifacts_dir"], "matrix_layout.json"))
    tr = data.load_real(cfg, "train", feats)
    synth, _ = data.load_all_synthetic(cfg, cfg["synthetic"]["main_variant"], feats, scaler)
    cols = [("réel", tr)] + [(f"GAN {m}", synth[m]) for m in synth]
    fig, axes = plt.subplots(len(T), len(cols), figsize=(2.6 * len(cols), 2.6 * len(T)), squeeze=False)
    pad = layout.mask == 0
    for i, t in enumerate(T):
        for j, (name, df) in enumerate(cols):
            X = np.clip(scaler.transform(df[df.label == t][layout.features]).to_numpy(), -1, 1).mean(0)
            Mx = np.ma.array(layout.to_matrix(X[None])[0, 0], mask=pad)
            ax = axes[i][j]
            im = ax.imshow(Mx, cmap="magma", vmin=-1, vmax=1)
            ys, xs = np.where(pad)
            ax.scatter(xs, ys, marker="x", s=15, c="#999")
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(name, fontsize=10)
            if j == 0:
                ax.set_ylabel(t, fontsize=9)
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.6, label="valeur normalisée moyenne")
    fig.suptitle("Représentation 8×8 : flux moyen réel vs synthétique (× = case de remplissage)", fontsize=11)
    _save(fig, os.path.join(F, "13_matrices_8x8.png"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--skip-data", action="store_true", help="ne fait que les figures tirées des résultats")
    a = ap.parse_args()
    cfg = data.load_config(a.config)
    R = cfg["paths"]["results_dir"]
    F = os.path.join(R, "figures")
    T = cfg["classes"]["targets"]
    runs = _runs(R)
    labels = sorted(runs[0]["metrics"]["per_class"])
    dashboard(runs, T, F)
    seed_spread(runs, F)
    delta_heatmap(runs, labels, F)
    precision_recall(runs, T, F)
    for clf in dict.fromkeys(r["clf"] for r in runs):
        rare_confusions(runs, labels, T, F, clf)
    if not a.skip_data:
        pca_real_vs_synth(cfg, T, F)
        matrices_8x8(cfg, T, F)


if __name__ == "__main__":
    main()