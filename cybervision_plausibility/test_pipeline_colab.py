"""Tests du pipeline Colab : cas λ = 0 (aucun arrêt sur un résultat scientifique) et forçage réservé au smoke."""
from __future__ import annotations

import json

import pytest

import pipeline_colab as pc


def test_forcer_zero_reserve_au_smoke(tmp_path):
    with pytest.raises(ValueError, match="SMOKE"):
        pc.Contexte(tmp_path, tmp_path, smoke=False, device="cpu", forcer_zero=("lambda_plaus",))
    with pytest.raises(ValueError, match="inconnues"):
        pc.Contexte(tmp_path, tmp_path, smoke=True, device="cpu", forcer_zero=("lambda_x",))
    assert pc.Contexte(tmp_path, tmp_path, smoke=True, device="cpu", forcer_zero=("lambda_cls",)).forcer_zero == ("lambda_cls",)


def test_forcer_choix_zero_ecrit_un_choix_marque(tmp_path):
    f = tmp_path / "choix.json"
    r = pc._forcer_choix_zero(f, {"lambda_retenu": 0.1, "run": "B"}, "lambda_retenu", "A_c2_seed42")
    ecrit = json.loads(f.read_text(encoding="utf-8"))
    assert r == ecrit and ecrit["lambda_retenu"] == 0.0 and ecrit["run"] == "A_c2_seed42" and ecrit["force_smoke"] is True
