"""Tests de la tâche 1 (v2) : P3 lit le fichier commun P1/P3 des contraintes.

Lancer depuis la racine de la repo :
    python -m pytest -q cybervision_plausibility
"""
from __future__ import annotations

import json

import pandas as pd
import pytest

import contraintes as ct

CATALOGUE_V1 = ct.DOSSIER / "resultats" / "v1" / "catalogue_contraintes.csv"


def _ecrire(tmp_path, regles: dict) -> str:
    chemin = tmp_path / "contraintes.json"
    chemin.write_text(json.dumps({"seuil": 0.01, "classes_cibles": [], "regles": regles},
                                 ensure_ascii=False), encoding="utf-8")
    return chemin


def _regle(decision: str, imposee: bool, reparee: bool = False) -> dict:
    return {"decision": decision, "imposee_modele_B": imposee, "reparee_P3": reparee,
            "taux_global": 0.0, "max_classes_cibles": 0.0}


def test_meme_ensemble_de_144_regles_que_le_catalogue_v1():
    v1 = pd.read_csv(CATALOGUE_V1).query("decision == 'gardée'")["regle"]
    v2 = ct.regles_imposees()
    assert len(v2) == len(set(v2)) == 144
    assert set(v2) == set(v1)


def test_regles_non_imposees_du_fichier_commun():
    """2 règles « à surveiller » + 1 « écartée » : les relations IAT <= durée (anomalies de P1)."""
    surveiller, ecartees = ct.regles_a_surveiller(), ct.regles_ecartees()
    assert sorted(surveiller) == ["rel:bwd_iat_total<=flow_duration", "rel:flow_iat_max<=flow_duration"]
    assert ecartees == ["rel:fwd_iat_total<=flow_duration"]
    toutes = set(ct.charger()["regles"])
    assert set(ct.regles_imposees()) | set(surveiller) | set(ecartees) == toutes
    assert not set(ct.regles_imposees()) & (set(surveiller) | set(ecartees))


def test_decision_avec_ou_sans_accent(tmp_path):
    chemin = _ecrire(tmp_path, {"r1": _regle("gardee", True), "r2": _regle("gardée", True),
                                "r3": _regle("Gardée", True), "r4": _regle("à surveiller", False),
                                "r5": _regle("écartée", False)})
    assert ct.regles_imposees(chemin) == ["r1", "r2", "r3"]
    assert ct.regles_a_surveiller(chemin) == ["r4"]
    assert ct.regles_ecartees(chemin) == ["r5"]


def test_gardee_mais_non_imposee_est_exclue(tmp_path):
    chemin = _ecrire(tmp_path, {"r1": _regle("gardee", True), "r2": _regle("gardee", False),
                                "r3": _regle("a surveiller", True)})
    assert ct.regles_imposees(chemin) == ["r1"]


def test_decision_inconnue_refusee(tmp_path):
    chemin = _ecrire(tmp_path, {"r1": _regle("garde", True)})
    with pytest.raises(ValueError, match="décision inconnue"):
        ct.regles_imposees(chemin)
