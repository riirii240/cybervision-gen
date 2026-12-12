"""Contraintes de plausibilité : source unique commune P1 / P3 (v2).

Depuis la v2, P3 ne lit plus son propre catalogue (`resultats/v1/catalogue_contraintes.csv`,
conservé comme trace de la v1) mais le fichier commun écrit par la Personne 1 :

    cybervision_data/artifacts/contraintes_harmonisees.json
    {"seuil", "classes_cibles",
     "regles": {nom: {decision, imposee_modele_B, reparee_P3, taux_global, max_classes_cibles}},
     "anomalies_temporelles"}

Une règle est IMPOSÉE (pénalité du modèle B, réparation) si
    decision == "gardee"  ET  imposee_modele_B.

Les décisions sont comparées sans accents ni majuscules : P1 écrit « gardee », le catalogue
v1 écrivait « gardée » ; les deux désignent la même décision.
"""
from __future__ import annotations

import json
import unicodedata
from pathlib import Path

DOSSIER = Path(__file__).resolve().parent
ARTEFACTS = DOSSIER.parent / "cybervision_data" / "artifacts"
CONTRAINTES = ARTEFACTS / "contraintes_harmonisees.json"

GARDEE, A_SURVEILLER, ECARTEE = "gardee", "a surveiller", "ecartee"
DECISIONS = (GARDEE, A_SURVEILLER, ECARTEE)


def normaliser_decision(decision: str) -> str:
    """'Gardée' -> 'gardee', 'à surveiller' -> 'a surveiller' (sans accents, minuscules)."""
    sans_accents = unicodedata.normalize("NFKD", str(decision))
    sans_accents = "".join(c for c in sans_accents if not unicodedata.combining(c))
    return " ".join(sans_accents.lower().split())


def charger(chemin: str | Path = CONTRAINTES) -> dict:
    """Lit le fichier commun et vérifie que chaque décision est connue."""
    contenu = json.loads(Path(chemin).read_text(encoding="utf-8"))
    regles = contenu.get("regles")
    if not isinstance(regles, dict) or not regles:
        raise ValueError(f"{chemin} : clé 'regles' absente ou vide.")
    for nom, regle in regles.items():
        if normaliser_decision(regle.get("decision", "")) not in DECISIONS:
            raise ValueError(f"{chemin} : décision inconnue pour {nom} : {regle.get('decision')!r}")
    return contenu


def _selection(chemin: str | Path, garder) -> list[str]:
    """Noms des règles retenues par `garder`, dans l'ordre du fichier de P1."""
    return [nom for nom, r in charger(chemin)["regles"].items() if garder(r)]


def regles_imposees(chemin: str | Path = CONTRAINTES) -> list[str]:
    """Règles imposées au générateur et réparées : decision == gardee ET imposee_modele_B."""
    return _selection(chemin, lambda r: normaliser_decision(r["decision"]) == GARDEE
                      and bool(r.get("imposee_modele_B", False)))


def regles_a_surveiller(chemin: str | Path = CONTRAINTES) -> list[str]:
    """Non imposées, mais violations mesurées et rapportées à part."""
    return _selection(chemin, lambda r: normaliser_decision(r["decision"]) == A_SURVEILLER)


def regles_ecartees(chemin: str | Path = CONTRAINTES) -> list[str]:
    """Ni imposées ni réparées : seulement documentées."""
    return _selection(chemin, lambda r: normaliser_decision(r["decision"]) == ECARTEE)


def regles_reparees_p3(chemin: str | Path = CONTRAINTES) -> list[str]:
    """Relations que P1 indique comme réparées par P3 (drapeau reparee_P3)."""
    return _selection(chemin, lambda r: bool(r.get("reparee_P3", False)))
