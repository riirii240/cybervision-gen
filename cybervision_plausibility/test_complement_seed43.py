"""Complément de confirmation seed 43 : définition des runs, choix figés, candidats de la comparaison finale."""
import json

import pytest

import calibration_cls as cc
import calibration_lambda as cl
import comparaison_finale as cf
import complement_seed43 as c43


def _choix(tmp_path, lam=0.3):
    p = tmp_path / "choix_plaus.json"
    p.write_text(json.dumps({"lambda_retenu": lam, "run": cl.nom_run_b(lam, 42)}), encoding="utf-8")
    return p


def test_trois_runs_seed_43_lambda_lu_dans_le_fichier(tmp_path):
    defs = c43.definition_runs(_choix(tmp_path, 0.3))
    assert [d["nom"] for d in defs] == ["B_c2_lambda0p3_seed43", "B_cls_c2_lcls0p1_seed43", "B_cls_c2_lcls1p0_seed43"]
    assert defs[0]["surcharges"] == {"plausibilite": {"lambda": 0.3}}
    assert [d["surcharges"]["classification_auxiliaire"]["lambda"] for d in defs[1:]] == [0.1, 1.0]
    assert all(d["surcharges"]["plausibilite"]["lambda"] == 0.3 for d in defs[1:])
    assert c43.noms_a_mesurer(_choix(tmp_path, 0.3))[0] == cl.nom_run_a(43)
    with pytest.raises(ValueError, match="B = A"):
        c43.definition_runs(_choix(tmp_path, 0.0))


def test_les_fichiers_de_choix_ne_sont_jamais_modifies(tmp_path, monkeypatch):
    figes = tmp_path / "choix.json"
    figes.write_text('{"lambda_cls_retenu": 0.0}', encoding="utf-8")
    monkeypatch.setattr(c43, "fichiers_figes", lambda: [figes])
    lances = []
    monkeypatch.setattr(c43, "lancer", lambda *a, **k: lances.append(k["run_name"]))
    c43.lancer_complement(tmp_path / "runs", choix_plaus=_choix(tmp_path))
    assert lances == ["B_c2_lambda0p3_seed43", "B_cls_c2_lcls0p1_seed43", "B_cls_c2_lcls1p0_seed43"]

    def triche(*a, **k):
        figes.write_text('{"lambda_cls_retenu": 1.0}', encoding="utf-8")
    monkeypatch.setattr(c43, "lancer", triche)
    with pytest.raises(RuntimeError, match="fichier de choix"):
        c43.lancer_complement(tmp_path / "runs", choix_plaus=_choix(tmp_path))


def test_candidats_seed_43_seulement_s_ils_existent(tmp_path):
    assert cf.runs_candidats_cls(43, tmp_path) == {}
    run = tmp_path / cc.nom_run_cls(0.1, 43)
    run.mkdir()
    (run / "p3_validation.json").write_text("{}", encoding="utf-8")
    assert list(cf.runs_candidats_cls(43, tmp_path)) == ["C_aux_l0p1"]
    assert len(cf.runs_candidats_cls(42, tmp_path)) == 3          # seed 42 : les trois, présents ou non (signalés absents)
