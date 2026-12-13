"""Figures de l'évaluation v2 (P4), à partir de results_v2/all_runs_v2.csv.

    python -m cvgen_eval.figures_v2 --config config_v2.yaml

Sorties dans results_v2/figures/ :
  v2_01_f1_rares.png        F1 moyen des classes rares, par scénario et ratio (chaque point = un entraînement)
  v2_02_gain_vs_reel.png    gain apparié par rapport au réel seul (même graine de classifieur)
  v2_03_par_classe.png      F1 de Bot, PortScan, DoS Slowhttptest (ratio 1)
  v2_04_pr_auc.png          PR-AUC moyenne des classes rares
  v2_05_variance.png        part de la variance : graine du GAN contre graine du classifieur
  v2_06_regime_reduit.png   F1 rares selon la taille du train (1, 5, 10, 100 %), si results_v2_frac* existent
Toutes les figures portent sur le TEST réel ; aucun choix n'y est fait.
"""
from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import data  # noqa: E402

COL = {"réel": "#666666", "réel+poids": "#f2a600", "smote": "#257de0", "A": "#f47230", "B_recon": "#00b894"}
NOM = {"réel": "Réel seul", "réel+poids": "Réel + poids", "smote": "SMOTE", "A": "GAN A", "B_recon": "GAN B_recon"}
COURT = {"réel": "Réel\nseul", "réel+poids": "Réel\n+ poids", "smote": "SMOTE", "A": "A", "B_recon": "B_recon"}
ORDRE = ["réel", "réel+poids", "smote", "A", "B_recon"]
CIBLES = ["Bot", "PortScan", "DoS Slowhttptest"]
CLF = {"rf": "Random Forest", "mlp": "MLP"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8})


def _groupes(d):
    """Liste ordonnée des (famille, ratio) présents, avec une étiquette courte."""
    out = []
    for fam in ORDRE:
        for r in sorted(d.loc[d.famille == fam, "ratio"].dropna().unique()) or [np.nan]:
            if ((d.famille == fam) & ((d.ratio == r) | (np.isnan(r) & d.ratio.isna()))).any():
                out.append((fam, r, COURT[fam] if np.isnan(r) else f"{COURT[fam]}\n×{r:g}"))
    return out


def _sel(d, fam, r):
    return d[(d.famille == fam) & ((d.ratio == r) if not np.isnan(r) else d.ratio.isna())]


def dots(df, metric, titre, ylabel, path, ref_line=True):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    for ax, clf in zip(axes, ["rf", "mlp"]):
        d = df[df.clf == clf]
        g = _groupes(d)
        rng = np.random.default_rng(0)
        for i, (fam, r, lab) in enumerate(g):
            v = _sel(d, fam, r)[metric].to_numpy()
            ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=16, color=COL[fam], alpha=0.45,
                       edgecolors="white", linewidths=0.5, zorder=2)
            ax.errorbar(i, v.mean(), yerr=v.std(ddof=1) if len(v) > 1 else 0, fmt="o", ms=7,
                        color=COL[fam], ecolor=COL[fam], elinewidth=2, capsize=0, zorder=3,
                        markeredgecolor="white", markeredgewidth=1.5)
        if ref_line:
            base = d[d.famille == "réel"][metric].mean()
            ax.axhline(base, color=INK2, lw=1, ls="--", zorder=1)
            ax.annotate("réel seul", (len(g) - 0.5, base), color=INK2, fontsize=8, va="bottom", ha="right")
        ax.set_xticks(range(len(g)), [x[2] for x in g], fontsize=8)
        ax.set_title(CLF[clf], color=INK, loc="left", fontsize=10, fontweight="bold")
        ax.set_ylabel(ylabel)
    fig.suptitle(titre, x=0.01, ha="left", color=INK, fontsize=11)
    fig.text(0.01, 0.005, "Point plein = moyenne ; trait = ± 1 écart-type ; points clairs = chaque entraînement (graines GAN × graines classifieur). Test réel.",
             color=INK2, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def gains(df, path):
    t = df[df.split == "test"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    for ax, clf in zip(axes, ["rf", "mlp"]):
        d = t[t.clf == clf]
        base = d[d.famille == "réel"].set_index("seed")["macro_f1_targets"]
        d = d[d.famille != "réel"]
        g = _groupes(d)
        for i, (fam, r, lab) in enumerate(g):
            s = _sel(d, fam, r)
            delta = s["macro_f1_targets"].to_numpy() - base.loc[s["seed"]].to_numpy()
            ax.scatter(np.full(len(delta), i) + np.linspace(-0.12, 0.12, len(delta)), delta, s=16,
                       color=COL[fam], alpha=0.5, edgecolors="white", linewidths=0.5, zorder=2)
            ax.bar(i, delta.mean(), width=0.55, color=COL[fam], alpha=0.85, zorder=1)
        ax.axhline(0, color=INK, lw=1)
        ax.set_xticks(range(len(g)), [x[2] for x in g], fontsize=8)
        ax.set_title(CLF[clf], color=INK, loc="left", fontsize=10, fontweight="bold")
        ax.set_ylabel("Δ F1 classes rares vs réel seul")
    fig.suptitle("Gain apparié par rapport au réel seul (barre = moyenne, points = chaque paire de graines)",
                 x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def par_classe(df, path, ratio=1.0):
    t = df[(df.split == "test") & ((df.ratio == ratio) | df.ratio.isna())]
    fams = [f for f in ORDRE if f in t.famille.unique()]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    w = 0.8 / len(fams)
    for ax, clf in zip(axes, ["rf", "mlp"]):
        d = t[t.clf == clf]
        for j, fam in enumerate([f for f in fams if f in d.famille.unique()]):
            s = d[d.famille == fam]
            m = [s[f"{c}|f1"].mean() for c in CIBLES]
            e = [s[f"{c}|f1"].std(ddof=1) for c in CIBLES]
            x = np.arange(len(CIBLES)) - 0.4 + w * (j + 0.5)
            ax.bar(x, m, width=w * 0.9, color=COL[fam], label=NOM[fam], zorder=2)
            ax.errorbar(x, m, yerr=e, fmt="none", ecolor=INK2, elinewidth=1, zorder=3)
        ax.set_xticks(range(len(CIBLES)), CIBLES)
        ax.set_ylim(0, 1)
        ax.set_title(CLF[clf], color=INK, loc="left", fontsize=10, fontweight="bold")
        ax.set_ylabel("F1 (test)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=8, ncol=5, loc="upper right", bbox_to_anchor=(0.99, 0.99))
    fig.suptitle(f"F1 par classe rare (augmentations au ratio {ratio:g} ; moyenne ± écart-type)",
                 x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def variance(deltas, path):
    d = deltas[(deltas.metric == "macro_f1_targets") & deltas.famille.isin(["A", "B_recon"])].copy()
    d["lab"] = d.apply(lambda r: f"{CLF[r.clf].replace('Random Forest', 'RF')}\n{COURT[r.famille]} ×{r.ratio:g}", axis=1)
    fig, ax = plt.subplots(figsize=(12, 4))
    x = np.arange(len(d))
    ax.bar(x - 0.2, d.sd_entre_graines_gan, width=0.38, color="#257de0", label="entre graines du GAN", zorder=2)
    ax.bar(x + 0.2, d.sd_entre_graines_clf, width=0.38, color="#f47230", label="entre graines du classifieur", zorder=2)
    ax.set_xticks(x, d.lab, fontsize=7.5)
    ax.set_ylabel("écart-type du gain (F1 rares)")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title("D'où vient la variabilité ? Graine du GAN contre graine du classifieur (test)",
                 loc="left", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def regime_reduit(R, path, fracs=(0.01, 0.05, 0.1)):
    """F1 rares (test) selon la fraction du train. Pour SMOTE / GAN, meilleur ratio sur le TEST (lecture descriptive)."""
    base = os.path.dirname(os.path.abspath(R))
    lignes = []
    for f in list(fracs) + [1.0]:
        d = R if f == 1.0 else os.path.join(base, f"{os.path.basename(os.path.abspath(R))}_frac{f:g}")
        fp = os.path.join(d, "all_runs_v2.csv")
        if not os.path.exists(fp):
            print("  absent, ignoré :", fp)
            continue
        x = pd.read_csv(fp)
        x = x[(x.split == "test") & (x.variant == "principale")]
        x["frac"] = f
        lignes.append(x)
    if len(lignes) < 2:
        print("  régime réduit : pas assez de fractions, figure non tracée")
        return
    d = pd.concat(lignes)
    d["ratio"] = d["ratio"].fillna(-1)
    m = d.groupby(["clf", "famille", "ratio", "frac"])["macro_f1_targets"].agg(["mean", "std"]).reset_index()
    best = m.sort_values("mean").groupby(["clf", "famille", "frac"]).tail(1)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, clf in zip(axes, ["rf", "mlp"]):
        for fam in ORDRE:
            b = best[(best.clf == clf) & (best.famille == fam)].sort_values("frac")
            if b.empty:
                continue
            xs = b["frac"] * 100
            ax.errorbar(xs, b["mean"], yerr=b["std"].fillna(0), color=COL[fam], lw=2, marker="o", ms=6,
                        capsize=3, label=NOM[fam])
        ax.set_xscale("log")
        ax.set_xticks([1, 5, 10, 100])
        ax.minorticks_off()
        ax.set_xticklabels(["1 %", "5 %", "10 %", "100 %"])
        ax.set_xlim(0.7, 150)
        ax.set_title(CLF[clf], color=INK, fontsize=10, loc="left")
        ax.set_xlabel("part du train réel utilisée")
    axes[0].set_ylabel("F1 classes rares (test)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(l), frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Avec peu de données, seule la pondération aide le RF ; ni SMOTE ni le GAN", y=1.1, fontsize=11,
                 color=INK)
    fig.text(0.01, -0.06, "SMOTE / GAN : meilleur ratio par fraction (descriptif). Barres : ± 1 écart-type sur 3 graines.",
             fontsize=7.5, color=INK2)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_v2.yaml")
    a = ap.parse_args()
    cfg = data.load_config(a.config)
    R = cfg["paths"]["results_dir"]
    F = os.path.join(R, "figures")
    os.makedirs(F, exist_ok=True)
    df = pd.read_csv(os.path.join(R, "all_runs_v2.csv"))
    df = df[df.variant == "principale"]
    t = df[df.split == "test"]
    dots(t, "macro_f1_targets", "F1 moyen des 3 classes rares — test réel", "F1 classes rares",
         os.path.join(F, "v2_01_f1_rares.png"))
    gains(df, os.path.join(F, "v2_02_gain_vs_reel.png"))
    par_classe(df, os.path.join(F, "v2_03_par_classe.png"))
    dots(t, "pr_auc_targets", "PR-AUC moyenne des 3 classes rares — test réel", "PR-AUC classes rares",
         os.path.join(F, "v2_04_pr_auc.png"))
    variance(pd.read_csv(os.path.join(R, "deltas_vs_real_test_v2.csv")), os.path.join(F, "v2_05_variance.png"))
    regime_reduit(R, os.path.join(F, "v2_06_regime_reduit.png"))
    print("Figures écrites dans", F)


if __name__ == "__main__":
    main()