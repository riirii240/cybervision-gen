"""Tests des outils du rapport v2 : distances des runs, bruit de la forêt, vérification des chiffres."""
from __future__ import annotations

import json

import pandas as pd
import pytest

from cybervision_plausibility.outils import bruit_rf_plateformes as bruit
from cybervision_plausibility.outils import distances_runs as dist
from cybervision_plausibility.outils import verifier_chiffres_rapport as vcr


def _run(dossier, nom, seed, distance, penalite):
    d = dossier / nom
    d.mkdir(parents=True)
    (d / "p3_validation.json").write_text(json.dumps({
        "seed": seed, "critic_updates": 10000, "generator_updates": 2000,
        "val_distribution_distance": distance, "penalite_plausibilite": penalite,
        "validation_protocol_sha256": "82563aec" + "0" * 56, "plateforme": "Linux-6.6-x86_64",
    }), encoding="utf-8")


def test_distances_runs_moyenne_ecart_type_et_seed_unique(tmp_path):
    _run(tmp_path, "A_c2_seed42", 42, 0.10, 0.20)
    _run(tmp_path, "A_c2_seed43", 43, 0.12, 0.22)
    _run(tmp_path, "C_proj_c2_seed42", 42, 0.11, 0.05)
    _run(tmp_path, "B_c2_lambda0p1_seed42", 42, 0.107, 0.06)
    df = dist.collecter(tmp_path)
    assert set(df["modele"]) == {"A", "C_proj", "B_c2_lambda0p1"}
    agg = dist.agreger(df).set_index("modele")
    assert agg.loc["A", "n_seeds"] == 2
    assert agg.loc["A", "distance_finale_moyenne"] == pytest.approx(0.11)
    assert agg.loc["A", "distance_finale_ecart_type"] == pytest.approx(0.0141421356, rel=1e-6)  # ddof = 1
    assert pd.isna(agg.loc["C_proj", "distance_finale_ecart_type"])


def test_distances_runs_sans_run_echoue(tmp_path):
    with pytest.raises(FileNotFoundError):
        dist.collecter(tmp_path)


def test_bruit_rf_ecarts_en_points(tmp_path):
    lignes = []
    for classe, colab, windows in (("Bot", 0.01, 0.02), ("moyenne_rares", 0.30, 0.3129)):
        lignes.append({"modele": "A", "seed": 42, "classe": classe, "metrique": "fidelite_rf_apres", "valeur": colab})
    ref = pd.DataFrame(lignes + [{"modele": "A", "seed": 42, "classe": "Bot", "metrique": "diversite_avant", "valeur": 0.8}])
    aut = ref.copy()
    aut.loc[0, "valeur"], aut.loc[1, "valeur"], aut.loc[2, "valeur"] = 0.02, 0.3129, 0.8001
    for nom, df in (("ref", ref), ("aut", aut)):
        (tmp_path / nom).mkdir()
        df.to_csv(tmp_path / nom / "metriques_par_seed.csv", index=False)
    _, resume = bruit.comparer(tmp_path / "ref", tmp_path / "aut")
    assert resume["ecart_max_points_par_classe"] == pytest.approx(1.0)
    assert resume["ecart_max_points_moyenne_rares"] == pytest.approx(1.29)
    assert resume["ecart_max_hors_rf"] == pytest.approx(1e-4)


def test_extraction_ignore_code_liens_et_empreintes():
    texte = ("Distance 0,10416 et 3 089 flux, `B_c2_lambda0p3_seed42` ignoré, empreinte 82563aec… ignorée.\n"
             "```\npython x.py --seed 4242\n```\n"
             "![figure](resultats/v2/01_fig.png) λ = 0,3 ; lr 1e-4.\n")
    nombres = [(brut, v, d) for _, brut, v, d, _ in vcr.extraire(texte)]
    assert ("0,10416", 0.10416, 5) in nombres
    assert ("3 089", 3089.0, 0) in nombres
    assert ("0,3", 0.3, 1) in nombres
    bruts = {brut for brut, _, _ in nombres}
    assert not bruts & {"4242", "82563", "01", "0p3", "42"}   # code, empreinte, lien, nom de run ignorés


def test_correspondance_arrondi_et_pourcentage():
    assert vcr.correspond(32.36, 2, 0.32363333)       # fraction stockée, pourcentage écrit
    assert vcr.correspond(0.10416, 5, 0.10416233725)  # même arrondi
    assert vcr.correspond(0.1042, 4, 0.10416233)      # 0,10416 arrondi à 4 décimales
    assert not vcr.correspond(0.1041, 4, 0.10416233)  # arrondi différent


@pytest.mark.skipif(not (vcr.V2 / "distances_runs" / "par_run.csv").exists(), reason="résultats v2 absents")
def test_chaque_chiffre_du_rapport_a_une_source():
    res = vcr.verifier(git=False)
    assert len(res) > 100
    absents = res[res["statut"] == "ABSENT"]
    assert absents.empty, absents.to_string()


def test_contextes_tableau_inclut_entete_et_legende():
    from cybervision_plausibility.outils import verifier_coherence_rapport as coh
    texte = "| Mesure | A |\n|---|---|\n| Fidélité | 30,26 % |\n\n*Mesurée avant réparation.*\n\nTexte libre 30,55 %."
    ctx = {no: c for no, _, c in coh.contextes(texte)}
    assert "Fidélité" in ctx[3] and "avant réparation" in ctx[3]
    assert "avant réparation" not in ctx[7]


@pytest.mark.skipif(not (vcr.V2 / "comparaison_finale_complete" / "synthese_moyenne_ecart_type.csv").exists(),
                    reason="résultats v2 absents")
def test_rapport_coherent_avant_apres_et_sans_valeur_windows():
    from cybervision_plausibility.outils import verifier_coherence_rapport as coh
    problemes, _ = coh.verifier()
    assert problemes.empty, problemes.to_string()
