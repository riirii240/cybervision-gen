"""Tests de la tâche 5 (calibration de λ_cls) : lecture automatique de λ_plaus, configs, règle de choix.

Aucun run GPU, aucune donnée réelle.
"""
from __future__ import annotations

import json

import pytest
import yaml

import calibration_cls as cc
from test_calibration_lambda import C2


def _choix_plaus(tmp_path, lam=0.1, run="B_c2_lambda0p1_seed42"):
    chemin = tmp_path / "choix.json"
    chemin.write_text(json.dumps({"lambda_retenu": lam, "run": run}), encoding="utf-8")
    return chemin


def _meta(tmp_path, sha="ab" * 32):
    chemin = tmp_path / "meta.json"
    chemin.write_text(json.dumps({"sha256": sha}), encoding="utf-8")
    return chemin


# ----------------------------------------------------------------------------
# Configs : λ_plaus lu (pas codé en dur), λ_cls et SHA injectés, C2 inchangé
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("lam_plaus", [0.0, 0.03, 0.1, 0.3])
def test_lambda_plaus_lu_depuis_la_selection_de_la_tache_3(tmp_path, lam_plaus):
    for lam_cls in cc.LAMBDAS_CLS:
        config = cc.config_cls(lam_cls, choix_plaus=_choix_plaus(tmp_path, lam_plaus), meta_classifieur=_meta(tmp_path))
        assert config["plausibilite"]["lambda"] == lam_plaus
        assert config["classification_auxiliaire"]["lambda"] == lam_cls
        assert config["classification_auxiliaire"]["sha256"] == "ab" * 32


def test_la_base_yaml_ne_code_en_dur_ni_lambda_plaus_ni_lambda_cls():
    brut = yaml.safe_load(cc.BASE.read_text(encoding="utf-8"))
    assert "plausibilite" not in brut
    assert "lambda" not in brut["classification_auxiliaire"] and "sha256" not in brut["classification_auxiliaire"]


def test_configs_heritent_de_c2_et_ne_changent_que_les_cles_p3(tmp_path):
    c2 = yaml.safe_load(C2.read_text(encoding="utf-8"))
    for lam_cls in cc.LAMBDAS_CLS:
        config = cc.config_cls(lam_cls, choix_plaus=_choix_plaus(tmp_path), meta_classifieur=_meta(tmp_path))
        for section in ("model", "training", "validation", "paths"):
            assert config[section] == c2[section], (lam_cls, section)
        assert config["project"]["seed"] == 42 and config["model"].get("critique", "concat") == "concat"
    assert cc.LAMBDAS_CLS == (0.1, 0.5, 1.0)
    assert len(cc.plan(choix_plaus=_choix_plaus(tmp_path), meta_classifieur=_meta(tmp_path))) == 3


def test_selection_de_la_tache_3_absente_bloque(tmp_path):
    with pytest.raises(FileNotFoundError, match="tâche 3"):
        cc.config_cls(0.1, choix_plaus=tmp_path / "absent.json", meta_classifieur=_meta(tmp_path))


def test_surcharges_ne_peuvent_pas_changer_le_budget():
    from entrainement import charger_config
    with pytest.raises(ValueError, match="training"):
        charger_config(cc.BASE, surcharges={"training": {"critic_updates_budget": 1}})


# ----------------------------------------------------------------------------
# Règle de choix (fixée avant les runs)
# ----------------------------------------------------------------------------
def _l(run, lam_cls, distance=0.100, penalite=10.0, rappel=0.5, diversite=1.0, lam_plaus=0.1):
    return {"run": run, "classification_lambda": lam_cls, "plausibilite_lambda": lam_plaus,
            "val_distribution_distance": distance, "penalite_plausibilite": penalite,
            "rappel_rare_moyen": rappel, "diversite_rare_moyenne": diversite}


A = _l("A", 0.0, distance=0.100, penalite=20.0, rappel=0.40, diversite=1.0, lam_plaus=0.0)
B = _l("B", 0.0, distance=0.104, penalite=10.0, rappel=0.50, diversite=0.98)


def _choisir(*cls):
    tableau, choix = cc.selectionner_cls(A, B, list(cls))
    return tableau.set_index("run"), choix


def test_meilleur_rappel_parmi_les_candidats():
    t, c = _choisir(_l("c01", 0.1, rappel=0.55), _l("c05", 0.5, rappel=0.70), _l("c1", 1.0, rappel=0.60))
    assert c["lambda_cls_retenu"] == 0.5 and c["run"] == "c05"
    assert t["retenu"].sum() == 1 and t.loc["c05", "candidat"]


def test_exclut_distance_au_dela_de_110_pourcent_de_A():
    t, c = _choisir(_l("c01", 0.1, rappel=0.55), _l("c05", 0.5, rappel=0.90, distance=0.1100001))
    assert not t.loc["c05", "admissible"] and c["lambda_cls_retenu"] == 0.1
    t, _ = _choisir(_l("c05", 0.5, distance=0.110))                        # seuil inclus (0,100 × 1,10)
    assert t.loc["c05", "admissible"]


def test_exclut_penalite_plus_de_10_pourcent_au_dessus_de_B_retenu():
    t, c = _choisir(_l("c01", 0.1, rappel=0.55, penalite=10.0), _l("c05", 0.5, rappel=0.9, penalite=11.01))
    assert not t.loc["c05", "penalite_ok"] and c["lambda_cls_retenu"] == 0.1
    t, _ = _choisir(_l("c05", 0.5, penalite=11.0))                         # seuil inclus
    assert t.loc["c05", "penalite_ok"]


def test_penalite_comparee_a_B_retenu_et_non_a_A():
    """A a une pénalité de 20 : une pénalité de 15 est sous A mais 50 % au-dessus de B retenu (10)."""
    t, c = _choisir(_l("c05", 0.5, penalite=15.0, rappel=0.9))
    assert not t.loc["c05", "penalite_ok"] and c["lambda_cls_retenu"] == 0.0


def test_exclut_diversite_en_baisse_de_plus_de_10_pourcent_par_rapport_a_A():
    t, c = _choisir(_l("c01", 0.1, rappel=0.55, diversite=0.95), _l("c1", 1.0, rappel=0.9, diversite=0.899))
    assert not t.loc["c1", "diversite_ok"] and c["lambda_cls_retenu"] == 0.1
    t, _ = _choisir(_l("c1", 1.0, diversite=0.90))                         # seuil inclus
    assert t.loc["c1", "diversite_ok"]


def test_egalite_donne_le_plus_petit_lambda_cls():
    _, c = _choisir(_l("c1", 1.0, rappel=0.6), _l("c05", 0.5, rappel=0.6), _l("c01", 0.1, rappel=0.55))
    assert c["lambda_cls_retenu"] == 0.5


def test_aucun_candidat_donne_lambda_cls_0_sur_b_retenu():
    t, c = _choisir(_l("c01", 0.1, distance=0.2), _l("c05", 0.5, penalite=50.0), _l("c1", 1.0, diversite=0.5))
    assert c["lambda_cls_retenu"] == 0.0 and c["run"] == "B" and "λ_cls = 0" in c["raison"]
    assert not t["candidat"].any() and not t["retenu"].any()


def test_controle_equilibre_demande_si_la_penalite_remonte():
    _, c = _choisir(_l("c05", 0.5, penalite=10.5, rappel=0.7))             # +5 % : admis mais remonte
    assert c["lambda_cls_retenu"] == 0.5 and c["controle_equilibre_requis"] is True
    _, c = _choisir(_l("c05", 0.5, penalite=9.0, rappel=0.7))
    assert c["controle_equilibre_requis"] is False


def test_b_retenu_est_a_quand_lambda_plaus_vaut_0():
    """λ_plaus = 0 : B retenu = A, la tolérance de pénalité se calcule sur la pénalité de A."""
    _, c = cc.selectionner_cls(A, A, [_l("c05", 0.5, penalite=22.0), _l("c1", 1.0, penalite=22.1)])
    assert c["lambda_cls_retenu"] == 0.5 and c["seuil_penalite"] == pytest.approx(22.0)


def test_ecriture_des_resultats(tmp_path):
    tableau, choix = cc.selectionner_cls(A, B, [_l("c05", 0.5, rappel=0.7)])
    cc.ecrire_resultats(tableau, choix, tmp_path)
    assert json.loads((tmp_path / "choix.json").read_text(encoding="utf-8"))["lambda_cls_retenu"] == 0.5
    assert (tmp_path / "tableau.csv").is_file() and "λ_cls retenu" in (tmp_path / "tableau.md").read_text(encoding="utf-8")
