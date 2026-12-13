"""Étape 5 (P4 v2) : qualité des nouvelles générations (A de P2, B_recon de P3).

    python -m cvgen_eval.quality_v2 --config config_v2.yaml

Pour chaque modèle × graine du GAN × représentation (post-traitée, brute), ratio 1,
et pour SMOTE (même effectif) comme point de comparaison, par classe rare :
- violations des contraintes fiables (schéma P1), copies exactes et quasi-copies (τ de P1) ;
- distance de Wasserstein moyenne (distributions 1D) ;
- écart de corrélation : moyenne |corr_synth − corr_réel| sur les paires de variables ;
- fidélité : part reconnue dans sa classe par une forêt entraînée sur le réel seul,
  avec en référence la fidélité des vrais flux de validation.
Sorties : results_v2/qualite_v2.csv, results_v2/figures/qualite_v2.png
"""
from __future__ import annotations

import argparse
import logging
import os

import numpy as np
import pandas as pd

from . import data, models
from .quality import synthetic_quality
from .runner_v2 import Donnees, add_smote

log = logging.getLogger("cveval")


def corr_gap(Xs: np.ndarray, Xr: np.ndarray) -> float:
    """Moyenne des écarts absolus entre matrices de corrélation (variables constantes ignorées)."""
    keep = (Xs.std(0) > 1e-9) & (Xr.std(0) > 1e-9)
    if keep.sum() < 2:
        return float("nan")
    cs, cr = np.corrcoef(Xs[:, keep], rowvar=False), np.corrcoef(Xr[:, keep], rowvar=False)
    iu = np.triu_indices_from(cs, k=1)
    return float(np.nanmean(np.abs(cs[iu] - cr[iu])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_v2.yaml")
    ap.add_argument("--ratio", type=float, default=1.0)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = data.load_config(a.config)
    D = Donnees(cfg)
    schema, tau = data.load_schema(cfg), data.load_tau(cfg)
    R = cfg["paths"]["results_dir"]
    os.makedirs(os.path.join(R, "figures"), exist_ok=True)

    log.info("Forêt de fidélité (réel seul)…")
    fid = models.make_rf(cfg, cfg["seed"])
    fid.fit(models.features_for("rf", D.train, D.feats, D.scaler), D.train["label"])

    # Jeux à évaluer : GAN (chaque graine, chaque représentation) + SMOTE de même taille
    synth = {}
    for m in cfg["gan_models"]:
        for g in cfg["gan_seeds"]:
            for var, f in (("post", cfg["variant"]), ("brut", cfg["ablation_variant"])):
                got = D.load_gan(m, g, a.ratio, f)
                if got is not None:
                    synth[f"{m}|s{g}|{var}"] = got[0]
    sm = add_smote(D.train, D.feats, D.targets, a.ratio, D.scaler, cfg["smote_k"], 0)
    synth["SMOTE|-|-"] = sm.iloc[len(D.train):].reset_index(drop=True)
    log.info("Jeux évalués : %s", list(synth))

    q = synthetic_quality(D.train, synth, D.feats, D.targets, D.scaler, schema, tau,
                          20000, cfg["seed"], fid)
    # écart de corrélation + fidélité de référence (vrais flux de validation)
    gaps = []
    for _, r in q.iterrows():
        c = r["classe"]
        Xr = D.scaler.transform(D.train[D.train.label == c][D.feats]).to_numpy()
        if r["modèle"] == "réel (train)":
            v = D.val[D.val.label == c]
            Xv = D.scaler.transform(v[D.feats]).to_numpy()
            gaps.append(corr_gap(Xv, Xr))
            q.loc[_, "fidélité_%"] = 100 * float((fid.predict(
                models.features_for("rf", v, D.feats, D.scaler)) == c).mean())
        else:
            s = synth[r["modèle"]]
            gaps.append(corr_gap(D.scaler.transform(s[s.label == c][D.feats]).to_numpy(), Xr))
    q["ecart_corr"] = gaps
    q.loc[q["modèle"] == "réel (train)", "modèle"] = "réel (validation vs train)"
    parts = q["modèle"].str.split("|", expand=True).reindex(columns=[0, 1, 2])
    q.insert(0, "représentation", parts[2].fillna("-"))
    q.insert(0, "graine", parts[1].fillna("-"))
    q.insert(0, "source", parts[0])
    q = q.drop(columns="modèle").round(4)
    q.to_csv(os.path.join(R, "qualite_v2.csv"), index=False)

    # Résumé : moyenne sur les graines, représentation post-traitée
    s = q[(q["représentation"].isin(["post", "-"]))]
    cols = [c for c in ["violations_%", "quasi_copies_%", "wasserstein_moy", "ecart_corr", "fidélité_%"] if c in s]
    summ = s.groupby(["source", "classe"])[cols].mean().round(3)
    print("\n=== Qualité (ratio %g, post-traité, moyenne des graines GAN) ===" % a.ratio)
    print(summ.to_string())
    print("\nBrut vs post-traité (moyenne des classes) :")
    print(q[q.source.isin(cfg["gan_models"])].groupby(["source", "représentation"])[cols].mean().round(3).to_string())

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        piv = summ["fidélité_%"].unstack("classe")
        ax = piv.plot.bar(figsize=(8, 4), rot=0)
        ax.set_ylabel("fidélité (%)")
        ax.set_title("Part des flux reconnus dans leur classe par une forêt entraînée sur le réel")
        plt.tight_layout()
        plt.savefig(os.path.join(R, "figures", "qualite_v2_fidelite.png"), dpi=150)
    except Exception as e:  # la figure est un bonus
        log.warning("Figure non produite : %s", e)
    print("\nÉcrit :", os.path.join(R, "qualite_v2.csv"))


if __name__ == "__main__":
    main()
