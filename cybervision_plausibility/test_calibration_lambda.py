"""Tests de la tâche 3 (calibration de λ_plaus) : règle de choix, contrôles, cycle complet.

Aucun run GPU : le cycle complet tourne sur la mini-config synthétique de test_entrainement.
"""
from __future__ import annotations

import json

import pandas as pd
import pytest
import torch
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
def test_exclut_un_lambda_non_admissible_meme_meilleur():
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


def test_aucun_admissible_donne_lambda_0():
    b = [_ligne("b003", 0.03, 0.2, 1.0), _ligne("b01", 0.1, 0.111, 0.5)]    # tous au-delà de +10 %
    tableau, choix = cl.selectionner(A, b)
    assert choix["lambda_retenu"] == 0.0 and choix["run"] == "A"
    assert "aucune pénalité bénéfique" in choix["raison"]
    assert list(tableau.loc[tableau["retenu"], "run"]) == ["A"]


def test_penalite_la_plus_faible_et_non_lambda_maximum():
    """Tous admissibles : on prend la pénalité la plus faible (ici le plus petit λ), pas le λ maximum."""
    b = [_ligne("b003", 0.03, 0.101, 4.0), _ligne("b01", 0.1, 0.102, 6.0), _ligne("b03", 0.3, 0.103, 7.0)]
    _, choix = cl.selectionner(A, b)
    assert choix["lambda_retenu"] == 0.03 and choix["penalite_validation"] == 4.0


def test_admissibles_sans_reduction_donnent_lambda_0():
    """Admissibles mais pénalité ≥ celle de A (10) : aucune pénalité bénéfique, λ = 0."""
    b = [_ligne("b003", 0.03, 0.101, 12.0), _ligne("b01", 0.1, 0.102, 10.0)]   # 10 = A : pas une réduction
    tableau, choix = cl.selectionner(A, b)
    assert choix["lambda_retenu"] == 0.0 and "aucune pénalité bénéfique" in choix["raison"]
    assert list(tableau.loc[tableau["retenu"], "run"]) == ["A"]


def test_seul_l_admissible_qui_reduit_est_candidat():
    b = [_ligne("b003", 0.03, 0.101, 12.0), _ligne("b01", 0.1, 0.104, 9.5), _ligne("b03", 0.3, 0.2, 1.0)]
    _, choix = cl.selectionner(A, b)
    assert choix["lambda_retenu"] == 0.1 and choix["reduction_penalite_vs_A"] == pytest.approx(0.05)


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


# ----------------------------------------------------------------------------
# Empreinte selon la plateforme (écart Windows / Linux : bruit latent torch.randn, voir journal)
# ----------------------------------------------------------------------------
def test_empreinte_attendue_par_plateforme():
    import entrainement as en
    assert en.empreinte_attendue("Linux") == en.EMPREINTE_P2 == "82563aecd418b50a3a3cc3d971132e3fb4a7ef324d05282bfb079d08931ff3be"
    assert en.empreinte_attendue("Windows") == en.EMPREINTE_WINDOWS == "91d9107be13190985efeafb06376cfeb49bb2b1ad07a37f984a58bd403db1028"
    with pytest.raises(RuntimeError, match="non qualifiée"):
        en.empreinte_attendue("Darwin")
    import platform
    assert en.EMPREINTE_REFERENCE == en.empreinte_attendue(platform.system())


def test_runs_A_deja_faits_sur_linux_sont_acceptes_par_la_reprise_et_la_selection(tmp_path, monkeypatch):
    """Runs A terminés sur Colab (empreinte de P2) : `_etat_run` = terminé (ils ne sont pas relancés) et la sélection les accepte sur Linux."""
    import entrainement as en
    monkeypatch.setattr("platform.system", lambda: "Linux")
    racine = tmp_path / "runs"
    racine.mkdir()
    for seed in (42, 43):
        run = _faux_run(racine, cl.nom_run_a(seed), empreinte=en.EMPREINTE_P2, seed=seed)
        (run / "checkpoints").mkdir()
        torch.save({"critic_updates": 10000, "generator_updates": 2000}, run / "checkpoints" / "latest.pt")
        assert cl._etat_run(run) == "termine"                          # sauté par lancer_reference_a, jamais relancé
        assert cl.collecter(run, empreinte=en.empreinte_attendue(), seed=seed)["validation_protocol_sha256"] == en.EMPREINTE_P2
    # sous Windows, ces mêmes runs sont REFUSÉS (empreinte d'une autre plateforme : pas de mélange)
    with pytest.raises(ValueError, match="empreinte"):
        cl.collecter(racine / cl.nom_run_a(42), empreinte=en.empreinte_attendue("Windows"), seed=42)


def test_empreinte_reelle_de_la_validation_vaut_la_valeur_attendue_sur_cette_plateforme():
    import entrainement as en
    val = en.RACINE / "cybervision_data" / "data" / "processed" / "val_scaled.parquet"
    if not val.is_file():
        pytest.skip("val_scaled.parquet absent")
    config = yaml.safe_load(cl.C2.read_text(encoding="utf-8"))          # config P2 : A-C2
    assert en.protocole_validation(config).metadata["fingerprint_sha256"] == en.empreinte_attendue()
