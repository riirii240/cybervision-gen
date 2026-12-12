"""Tests de la tâche 3 (calibration de λ_plaus) : règle de choix, contrôles, cycle complet.

Aucun run GPU : le cycle complet tourne sur la mini-config synthétique de test_entrainement.
"""
from __future__ import annotations

import json

import pandas as pd
import pytest
import yaml

import calibration_lambda as cl
from entrainement import EMPREINTE_REFERENCE, charger_config
from test_entrainement import C2, mini_c2  # noqa: F401  (fixture)


def _ligne(run, lam, distance, penalite):
    return {"run": run, "plausibilite_lambda": lam, "val_distribution_distance": distance,
            "penalite_plausibilite": penalite, "penalite_ordre": penalite / 2}


A = _ligne("A", 0.0, 0.100, 10.0)


# ----------------------------------------------------------------------------
# Règle de choix (fixée avant les runs)
# ----------------------------------------------------------------------------
def test_retient_la_plus_forte_reduction_parmi_les_admissibles():
    b = [_ligne("b003", 0.03, 0.101, 8.0), _ligne("b01", 0.1, 0.105, 5.0),
         _ligne("b03", 0.3, 0.125, 1.0)]                        # 0,3 : meilleure pénalité mais distance > +10 %
    tableau, choix = cl.selectionner(A, b)
    assert choix["lambda_retenu"] == 0.1
    assert choix["reduction_penalite_vs_A"] == pytest.approx(0.5)
    assert tableau.set_index("run").loc["b03", "admissible"] == False  # noqa: E712
    assert tableau["retenu"].sum() == 1 and tableau.set_index("run").loc["b01", "retenu"]
    assert tableau.set_index("run").loc["A", "admissible"] is None
    assert tableau.set_index("run").loc["b01", "ecart_distance_A_P2"] == pytest.approx(0.105 - 0.10477)


def test_seuil_inclus_et_egalite_au_plus_petit_lambda():
    seuil = 0.100 * 1.10
    b = [_ligne("b01", 0.1, seuil, 5.0), _ligne("b003", 0.03, 0.100, 5.0), _ligne("b03", 0.3, seuil + 1e-9, 1.0)]
    tableau, choix = cl.selectionner(A, b)
    assert tableau.set_index("run").loc["b01", "admissible"] == True  # noqa: E712  (distance = seuil)
    assert choix["lambda_retenu"] == 0.03                        # même réduction : plus petit λ


def test_aucun_lambda_retenu():
    b = [_ligne("b003", 0.03, 0.2, 1.0), _ligne("b01", 0.1, 0.105, 12.0)]   # trop loin / pénalité en hausse
    tableau, choix = cl.selectionner(A, b)
    assert choix["lambda_retenu"] is None and "aucun" in choix["raison"]
    assert not tableau["retenu"].any()


# ----------------------------------------------------------------------------
# Contrôles des runs
# ----------------------------------------------------------------------------
def _faux_run(tmp_path, nom, *, empreinte=EMPREINTE_REFERENCE, seed=42, c=10000, g=2000):
    run = tmp_path / nom
    run.mkdir()
    (run / "config_effective.yaml").write_text(yaml.safe_dump(
        {"project": {"seed": seed}, "training": {"critic_updates_budget": 10000, "n_critic": 5}}))
    (run / "p3_validation.json").write_text(json.dumps(
        {"validation_protocol_sha256": empreinte, "critic_updates": c, "generator_updates": g,
         "val_distribution_distance": 0.1, "penalite_plausibilite": 1.0, "plausibilite_lambda": 0.0}))
    return run


def test_collecter_verifie_empreinte_seed_et_budget(tmp_path):
    assert cl.collecter(_faux_run(tmp_path, "ok"), empreinte=EMPREINTE_REFERENCE, seed=42)["run"] == "ok"
    for nom, kwargs, motif in (("e", {"empreinte": "8" * 64}, "empreinte"), ("s", {"seed": 43}, "seed"),
                               ("c", {"c": 9000}, "budget"), ("g", {"g": 1999}, "budget")):
        with pytest.raises(ValueError, match=motif):
            cl.collecter(_faux_run(tmp_path, nom, **kwargs), empreinte=EMPREINTE_REFERENCE, seed=42)


def test_configs_lambda_heritent_de_c2_et_ne_changent_que_lambda():
    c2 = yaml.safe_load(C2.read_text(encoding="utf-8"))
    for lam, chemin in cl.CONFIGS_LAMBDA.items():
        config = charger_config(chemin)
        assert config["plausibilite"]["lambda"] == lam
        for section in ("model", "training", "validation", "paths"):
            assert config[section] == c2[section], (lam, section)
        assert config["project"]["seed"] == 42
    assert len(cl.plan()) == 5


# ----------------------------------------------------------------------------
# Cycle complet (mini-config synthétique, CPU)
# ----------------------------------------------------------------------------
def test_cycle_complet_lancer_reprendre_selectionner(mini_c2, tmp_path):
    parent, dossier = mini_c2
    configs_b = {}
    for lam in (0.03, 0.3):
        chemin = dossier / f"b_{lam}.yaml"
        chemin.write_text(yaml.safe_dump({"herite_de": str(parent), "plausibilite": {"lambda": lam}}))
        configs_b[lam] = chemin
    racine = dossier / "runs"
    runs = cl.lancer_calibration(racine, seeds_a=(42,), lambdas=(0.03, 0.3), config_a=parent, configs_b=configs_b)
    assert [r.name for r in runs] == ["A_c2_seed42", "B_c2_lambda0p03_seed42", "B_c2_lambda0p3_seed42"]
    bilan_a = json.loads((runs[0] / "p3_validation.json").read_text(encoding="utf-8"))
    assert bilan_a["plausibilite_lambda"] == 0.0 and bilan_a["empreinte_reference"] is False   # données synthétiques

    # Relance : runs terminés sautés (checkpoints inchangés) ; run sans bilan : repris puis bilan réécrit.
    avant = {r.name: (r / "checkpoints" / "latest.pt").stat().st_mtime_ns for r in runs}
    (runs[1] / "p3_validation.json").unlink()
    cl.lancer_calibration(racine, seeds_a=(42,), lambdas=(0.03, 0.3), config_a=parent, configs_b=configs_b)
    assert (runs[1] / "p3_validation.json").is_file()
    assert {r.name: (r / "checkpoints" / "latest.pt").stat().st_mtime_ns for r in runs} == avant

    sortie = tmp_path / "resultats"
    tableau, choix = cl.selection_depuis_runs(racine, lambdas=(0.03, 0.3), empreinte=bilan_a["validation_protocol_sha256"],
                                              sortie=sortie)
    assert list(tableau["run"]) == ["A_c2_seed42", "B_c2_lambda0p03_seed42", "B_c2_lambda0p3_seed42"]
    assert (sortie / "tableau.csv").is_file() and (sortie / "tableau.md").is_file()
    assert json.loads((sortie / "choix.json").read_text(encoding="utf-8"))["distance_A"] == \
        bilan_a["val_distribution_distance"]
    with pytest.raises(ValueError, match="empreinte"):                  # empreinte de référence P1 exigée
        cl.selection_depuis_runs(racine, lambdas=(0.03, 0.3), sortie=sortie)
    assert pd.read_csv(sortie / "tableau.csv").shape[0] == 3
