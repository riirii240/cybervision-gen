"""Mesures de fidélité RF et de diversité, PARTAGÉES par la sélection de la tâche 5 et la comparaison de la tâche 8.

Définitions exactes (journal_P3.md, « Mesures partagées ») :

* Génération : `generer_protocole` — graine globale `torch.manual_seed(4242)` posée UNE fois, puis les 11 classes
  dans l'ordre de `label_encoding.json`, 5 000 flux par classe rare (Bot, PortScan, DoS Slowhttptest) et
  1 000 par autre classe, bruit z ~ N(0, I), espace normalisé [-1, 1] (sortie brute du générateur).
* Fidélité RF d'une classe c = (nombre d'exemples générés de classe c que la forêt classe c) / (nombre d'exemples
  générés de classe c). Forêt = `entrainer_juge` : RandomForest 200 arbres, random_state 42, entraînée sur le TRAIN
  réel seul (≤ 3 000 lignes par classe, tirage random_state 42), indépendante du classifieur auxiliaire ; la
  validation n'entre pas dans son entraînement. « Rappel moyen des classes rares » = moyenne simple des 3 fidélités.
* Diversité d'une classe c = moyenne, sur les variables « utiles » (écart-type réel du train > 1e-6, espace
  normalisé), de σ_généré / σ_réel (écarts-types sur les exemples de classe c) ; 1 = même dispersion que le réel,
  < 1 = effondrement. Diversité des classes rares = moyenne simple des 3 classes.
Le split test n'est jamais lu.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier

from cybervision_gan.evaluation.generate import generate_conditioned

CLASSES_RARES = ("Bot", "PortScan", "DoS Slowhttptest")
N_RARE, N_AUTRE = 5000, 1000
SEED_GENERATION = 4242                 # graine de génération (brief, tâche 11)
SEED_JUGE = 42                         # graine de la forêt (différente de celle de génération)
N_PAR_CLASSE_JUGE = 3000
SEUIL_ECART_TYPE = 1e-6


def entrainer_juge(train_scaled: pd.DataFrame, variables: list[str], n_par_classe: int = N_PAR_CLASSE_JUGE):
    """Forêt de fidélité : train réel uniquement."""
    echantillon = pd.concat([g.sample(n=min(len(g), n_par_classe), random_state=SEED_JUGE)
                             for _, g in train_scaled.groupby("label")])
    juge = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=SEED_JUGE)
    juge.fit(echantillon[variables].to_numpy(np.float32), echantillon["label"])
    return juge


def generer_protocole(generateur, latent_dim: int, labels: dict[str, int], variables: list[str],
                      seed: int = SEED_GENERATION, n_rare: int = N_RARE, n_autre: int = N_AUTRE,
                      device: str = "cpu") -> pd.DataFrame:
    torch.manual_seed(seed)
    morceaux = []
    for nom, index in labels.items():
        n = n_rare if nom in CLASSES_RARES else n_autre
        df = pd.DataFrame(generate_conditioned(generateur, index, n, latent_dim, device), columns=variables)
        df["label"], df["label_index"] = nom, index
        morceaux.append(df)
    return pd.concat(morceaux, ignore_index=True)


def fidelite_rf(juge, genere: pd.DataFrame, variables: list[str], classes: Iterable[str] = CLASSES_RARES
                ) -> dict[str, float]:
    """Part des exemples générés de chaque classe reconnus dans leur classe par la forêt."""
    etiquettes = genere["label"].to_numpy()
    predit = juge.predict(genere[variables].to_numpy(np.float32))
    return {c: float((predit[etiquettes == c] == c).mean()) for c in classes}


def diversite(genere: pd.DataFrame, train_scaled: pd.DataFrame, variables: list[str],
              classes: Iterable[str] = CLASSES_RARES) -> dict[str, float]:
    """Moyenne sur les variables utiles de σ_généré / σ_réel, par classe."""
    sortie = {}
    for c in classes:
        reel = train_scaled.loc[train_scaled["label"] == c, variables].to_numpy(np.float32)
        synt = genere.loc[genere["label"] == c, variables].to_numpy(np.float32)
        sigma = reel.std(axis=0)
        utiles = sigma > SEUIL_ECART_TYPE
        sortie[c] = float((synt.std(axis=0)[utiles] / sigma[utiles]).mean())
    return sortie


def mesurer(juge, genere: pd.DataFrame, train_scaled: pd.DataFrame, variables: list[str]) -> dict:
    """Fidélité et diversité par classe rare + moyennes simples (utilisé par les tâches 5 et 8)."""
    fid = fidelite_rf(juge, genere, variables)
    div = diversite(genere, train_scaled, variables)
    return {"fidelite_rf_par_classe": fid, "rappel_rare_moyen": float(np.mean(list(fid.values()))),
            "diversite_par_classe": div, "diversite_rare_moyenne": float(np.mean(list(div.values()))),
            "seed_generation": SEED_GENERATION, "n_par_classe_rare": N_RARE, "n_par_autre_classe": N_AUTRE}
