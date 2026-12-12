"""Mesures du régime réduit (tâche 10) : fidélité, diversité et surtout COPIES / DCR au train de la fraction.

Pour chaque run de la tâche 10 (A et variante retenue × 1 / 5 / 10 %) et, comme repère, les mêmes modèles à données complètes
(seed 42) : génération (`mesures_generation`, graine 4242), puis les mesures de `comparaison_finale.mesurer_run` calculées
contre le train RÉDUIT de la fraction (ce que le GAN a réellement vu) :
  - DCR = distance au plus proche voisin du train de la fraction (médiane), copies exactes, quasi-copies (seuil τ de P1) ;
  - repère « naturel » : DCR médiane et taux de quasi-copies des flux RÉELS de validation vers ce même train réduit
    (un exemple non mémorisé n'est pas à zéro) ;
  - fidélité RF : forêt du train COMPLET (juge indépendant, comparable entre régimes), diversité vs train réduit.
La fraction 1 % (20 flux Bot, 20 PortScan) est mise en avant dans `resume.md` : risque de mémorisation maximal.
Seed unique (42) : résultat non définitif. Le split test n'est jamais lu.
"""
from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DOSSIER = Path(__file__).resolve().parent
if str(DOSSIER) not in sys.path:
    sys.path.insert(0, str(DOSSIER))

import chemins  # noqa: E402
import comparaison_finale as cf  # noqa: E402
import mesures_generation as mg  # noqa: E402
import regime_reduit as rr  # noqa: E402
from cvgen_data.audit import nn_distances  # noqa: E402

SORTIE = chemins.RESULTATS_V2 / "regime_reduit_mesures"
MAX_REEL = 5000                              # flux réels de validation par classe pour le repère naturel
PLEIN = "plein"


def repere_naturel(val_scaled: pd.DataFrame, train_reduit: pd.DataFrame, variables: list[str], tau: dict,
                   classes=mg.CLASSES_RARES, graine: int = 42) -> dict[str, dict[str, float]]:
    """DCR médiane et taux de quasi-copies des flux réels de validation vers le train réduit (par classe)."""
    sortie = {}
    for c in classes:
        q = val_scaled.loc[val_scaled["label"] == c, variables]
        if len(q) > MAX_REEL:
            q = q.sample(n=MAX_REEL, random_state=graine)
        ref = train_reduit.loc[train_reduit["label"] == c, variables].to_numpy(np.float32)
        d = nn_distances(q.to_numpy(np.float32), ref)
        sortie[c] = {"n_val": int(len(q)), "n_train_reduit": int(len(ref)), "dcr_mediane_validation_reelle": float(np.median(d)),
                     "quasi_copies_validation_reelle": float((d <= tau[c]).mean())}
    return sortie


def reference_fraction(ref: cf.Reference, train_reduit: pd.DataFrame) -> cf.Reference:
    """Référence dont le train (DCR, diversité) est celui de la fraction ; la forêt de fidélité reste celle du train complet."""
    return dataclasses.replace(ref, train_scaled=train_reduit)


def mesurer_un_run(run_dir: Path, modele: str, fraction: float | None, ref: cf.Reference, train_reduit: pd.DataFrame,
                   **kw) -> tuple[pd.DataFrame, dict]:
    """Métriques (long format) d'un run + repère naturel. `ref` = référence à données complètes."""
    r = cf.mesurer_run(run_dir, modele, 42, reference_fraction(ref, train_reduit), **kw)
    m = r["metriques"].assign(fraction=PLEIN if fraction is None else rr.etiquette(fraction), run=Path(run_dir).name)
    return m, repere_naturel(ref.val_scaled, train_reduit, ref.variables, ref.tau)


def _tableau_dcr(metriques: pd.DataFrame, reperes: dict, fraction: str) -> pd.DataFrame:
    lignes = []
    for classe in mg.CLASSES_RARES:
        m = metriques[(metriques["fraction"] == fraction) & (metriques["classe"] == classe)]
        for modele in sorted(set(m["modele"])):
            v = m[m["modele"] == modele].set_index("metrique")["valeur"]
            rep = reperes[fraction][classe]
            lignes.append({"classe": classe, "modele": modele, "flux_train": rep["n_train_reduit"],
                           "DCR médiane (avant réparation)": v["dcr_mediane_avant"],
                           "DCR médiane (après réparation)": v["dcr_mediane_apres"],
                           "DCR médiane flux réels de validation": rep["dcr_mediane_validation_reelle"],
                           "copies exactes": v["copies_exactes_avant"], "quasi-copies": v["quasi_copies_avant"],
                           "quasi-copies, flux réels de validation": rep["quasi_copies_validation_reelle"],
                           "fidélité RF (avant)": v["fidelite_rf_avant"], "diversité (avant)": v["diversite_avant"]})
    return pd.DataFrame(lignes)


def ecrire_resume(metriques: pd.DataFrame, reperes: dict, sortie: Path, variante: str) -> None:
    ordre = [PLEIN] + [rr.etiquette(f) for f in sorted(rr.FRACTIONS, reverse=True)]
    presentes = [f for f in ordre if f in set(metriques["fraction"])]
    texte = ["# Régime réduit — copies et DCR (généré par `mesures_regime_reduit.py`)", "",
             f"Modèles : A et variante retenue ({variante}), seed 42 (seed unique : non définitif), `latest.pt`, génération graine 4242. "
             "DCR et quasi-copies mesurées contre le train RÉDUIT de la fraction ; fidélité RF = forêt du train complet ; "
             "colonnes « flux réels de validation » = repère d'un exemple non mémorisé.", ""]
    if rr.etiquette(0.01) in presentes:
        texte += ["## Mise en avant : fraction 1 % (20 flux Bot, 20 PortScan dans le train réduit)", "",
                  _tableau_dcr(metriques, reperes, rr.etiquette(0.01)).to_markdown(index=False, floatfmt=".4g"), "",
                  "Lecture : une DCR médiane des flux générés très inférieure à celle des flux réels de validation, ou un taux "
                  "de quasi-copies élevé, indique une mémorisation des quelques flux d'entraînement.", ""]
    for f in presentes:
        if f != rr.etiquette(0.01):
            texte += [f"## Fraction : {f}", "", _tableau_dcr(metriques, reperes, f).to_markdown(index=False, floatfmt=".4g"), ""]
    (Path(sortie) / "resume.md").write_text("\n".join(texte), encoding="utf-8")


def mesurer_regime_reduit(ref: cf.Reference, *, variante: str | None = None, run_root: Path = rr.cl.RUNS,
                          sortie: Path = SORTIE, donnees: Path = rr.DONNEES, fractions=rr.FRACTIONS,
                          avec_plein: bool = True, **kw) -> dict[str, Any]:
    """Mesure tous les runs terminés de la tâche 10 (+ données complètes) ; les runs absents sont listés, pas inventés."""
    variante = variante or rr.lire_variante_retenue()
    sortie = Path(sortie)
    sortie.mkdir(parents=True, exist_ok=True)
    jeux = ([None] if avec_plein else []) + list(fractions)
    mesures, reperes, manquants = [], {}, []
    for fraction in jeux:
        train_reduit = None
        for modele in ("A", variante):
            run_dir = Path(run_root) / rr.nom_run(modele, rr.SEED_REDUIT, fraction)
            if not (run_dir / "p3_validation.json").is_file():
                manquants.append({"modele": modele, "fraction": fraction, "run": str(run_dir)})
                continue
            if train_reduit is None:                                            # lu seulement si un run existe
                train_reduit = ref.train_scaled if fraction is None else pd.read_parquet(
                    Path(donnees) / "reduced" / rr.etiquette(fraction) / "train_scaled.parquet")
            m, rep = mesurer_un_run(run_dir, modele, fraction, ref, train_reduit, **kw)
            mesures.append(m)
            reperes[PLEIN if fraction is None else rr.etiquette(fraction)] = rep
    if not mesures:
        raise FileNotFoundError(f"Aucun run mesurable (régime réduit) dans {run_root} : {manquants}")
    metriques = pd.concat(mesures, ignore_index=True)
    metriques.to_csv(sortie / "metriques_par_run.csv", index=False, float_format="%.8g")
    (sortie / "reperes_validation_reelle.json").write_text(json.dumps(reperes, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(manquants, columns=["modele", "fraction", "run"]).to_csv(sortie / "runs_manquants.csv", index=False)
    ecrire_resume(metriques, reperes, sortie, variante)
    return {"metriques": metriques, "reperes": reperes, "manquants": manquants}
