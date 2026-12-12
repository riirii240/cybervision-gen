"""Tests de la tâche 6 (C_proj, C_proj + aux) et du câblage de B_recon : λ lus depuis les sélections, jamais en dur."""
from __future__ import annotations

import json

import pytest
import yaml

import variantes as va
from test_calibration_lambda import C2
from test_calibration_cls import _choix_plaus, _meta


def _choix_cls(tmp_path, lam=0.5):
    chemin = tmp_path / "choix_cls.json"
    chemin.write_text(json.dumps({"lambda_cls_retenu": lam}), encoding="utf-8")
    return chemin


def _kw(tmp_path, lam_plaus=0.1, lam_cls=0.5):
    return dict(choix_plaus=_choix_plaus(tmp_path, lam_plaus), choix_cls=_choix_cls(tmp_path, lam_cls),
                meta_classifieur=_meta(tmp_path))


def test_configs_yaml_ne_codent_en_dur_aucun_lambda():
    for chemin in va.VARIANTES.values():
        brut = yaml.safe_load(chemin.read_text(encoding="utf-8"))
        assert "plausibilite" not in brut, chemin.name
        assert "lambda" not in (brut.get("classification_auxiliaire") or {}), chemin.name
        assert "sha256" not in (brut.get("classification_auxiliaire") or {}), chemin.name


@pytest.mark.parametrize("lam_plaus,lam_cls", [(0.03, 0.1), (0.1, 0.5), (0.3, 1.0), (0.0, 0.5)])
def test_lambdas_lus_depuis_les_selections(tmp_path, lam_plaus, lam_cls):
    kw = _kw(tmp_path, lam_plaus, lam_cls)
    for v in va.VARIANTES:
        assert va.config_variante(v, **kw)["plausibilite"]["lambda"] == lam_plaus
    aux = va.config_variante("C_proj_aux", **kw)
    assert aux["classification_auxiliaire"]["lambda"] == lam_cls
    assert aux["classification_auxiliaire"]["sha256"] == "ab" * 32
    assert "lambda" not in (va.config_variante("C_proj", **kw).get("classification_auxiliaire") or {})


def test_un_seul_facteur_change_par_rapport_a_c2(tmp_path):
    c2 = yaml.safe_load(C2.read_text(encoding="utf-8"))
    kw = _kw(tmp_path)
    for v in va.VARIANTES:
        c = va.config_variante(v, **kw)
        for section in ("training", "validation", "paths"):
            assert c[section] == c2[section], (v, section)
        assert c["project"]["seed"] == 42 and c["training"]["critic_updates_budget"] == 10000
        assert {k: x for k, x in c["model"].items() if k != "critique"} == c2["model"]
    assert va.config_variante("C_proj", **kw)["model"]["critique"] == "projection"
    assert va.config_variante("C_proj_aux", **kw)["model"]["critique"] == "projection"
    assert va.config_variante("B_recon", **kw)["model"].get("critique", "concat") == "concat"
    assert va.config_variante("B_recon", **kw)["reconstruction"] == {"actif": True}
    assert not (va.config_variante("C_proj", **kw).get("reconstruction"))
    assert len(va.plan(**kw)) == 3


def test_selections_absentes_ou_lambda_cls_nul_bloquent(tmp_path):
    kw = _kw(tmp_path)
    with pytest.raises(FileNotFoundError, match="tâche 3"):
        va.config_variante("C_proj", **{**kw, "choix_plaus": tmp_path / "absent.json"})
    with pytest.raises(FileNotFoundError, match="tâche 5"):
        va.config_variante("C_proj_aux", **{**kw, "choix_cls": tmp_path / "absent.json"})
    va.config_variante("C_proj", **{**kw, "choix_cls": tmp_path / "absent.json"})      # C_proj n'a pas besoin de λ_cls
    with pytest.raises(ValueError, match="sans objet"):
        va.config_variante("C_proj_aux", **_kw(tmp_path, lam_cls=0.0))
    with pytest.raises(ValueError, match="inconnue"):
        va.surcharges("autre", **kw)
