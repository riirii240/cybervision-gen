"""Tests de la tâche 8 (comparaison finale) sur de FAUX runs : mini-config, 20 updates, données artificielles."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import yaml

import calibration_lambda as cl
import calibration_cls as cc
import comparaison as cp
import comparaison_finale as cf
import mesures_generation as mg
import variantes as va
from contraintes import ARTEFACTS, regles_a_surveiller
from cvgen_data.scaling import FlowScaler
from entrainement import lancer
from test_entrainement import _config_p3, mini_c2  # noqa: F401  (fixture)

N_RARE, N_AUTRE = 120, 40


def _choix(tmp_path, lam_plaus=0.1, lam_cls=0.0):
    p, c = tmp_path / "choix_plaus.json", tmp_path / "choix_cls.json"
    p.write_text(json.dumps({"lambda_retenu": lam_plaus, "run": "x"}), encoding="utf-8")
    c.write_text(json.dumps({"lambda_cls_retenu": lam_cls}), encoding="utf-8")
    return p, c


@pytest.fixture
def faux_runs(mini_c2, tmp_path):
    """A (seeds 42 et 43), B, C_proj, B_recon (seed 42) ; C_aux et C_proj_aux sans objet (λ_cls retenu = 0)."""
    parent, dossier = mini_c2
    racine = dossier / "runs"
    def faire(nom, seed, **cfg):
        return lancer(_config_p3(dossier, parent, **cfg), run_root=racine, run_name=nom, seed=seed)
    faire(cl.nom_run_a(42), 42); faire(cl.nom_run_a(43), 43)
    faire(cl.nom_run_b(0.1, 42), 42, plausibilite={"lambda": 0.1})
    faire(va.nom_run("C_proj", 42), 42, plausibilite={"lambda": 0.1}, model={"critique": "projection"})
    faire(va.nom_run("B_recon", 42), 42, plausibilite={"lambda": 0.1}, reconstruction={"actif": True})
    variables = json.loads((ARTEFACTS / "matrix_layout.json").read_text(encoding="utf-8"))["features"]
    scaler = FlowScaler.from_json(str(ARTEFACTS / "scaler.json"))
    train = pd.read_parquet(dossier / "processed" / "train_scaled.parquet")
    raw = scaler.inverse_transform(train[variables])
    raw["label"] = train["label"].to_numpy()
    ref = cf.Reference(
        schema=json.loads((ARTEFACTS / "feature_schema.json").read_text(encoding="utf-8")),
        labels=json.loads((ARTEFACTS / "label_encoding.json").read_text(encoding="utf-8")), variables=variables,
        train_raw=raw, train_scaled=train, scaler=scaler,
        tau=json.loads((ARTEFACTS / "nn_thresholds.json").read_text(encoding="utf-8"))["tau_per_class"],
        juge_equilibre=mg.entrainer_juge(train, variables), juge_naturel=cf.entrainer_juge_naturel(train, variables, n_arbres=10))
    empreinte = json.loads((racine / cl.nom_run_a(42) / "p3_validation.json").read_text())["validation_protocol_sha256"]
    return racine, ref, empreinte, _choix(tmp_path)


def _comparer(faux, tmp_path, seeds=(42, 43), **kw):
    racine, ref, empreinte, (p, c) = faux
    return cf.comparer(list(seeds), ref, run_root=racine, sortie=tmp_path / "sortie", choix_plaus=p, choix_cls=c,
                       empreinte=empreinte, n_rare=N_RARE, n_autre=N_AUTRE, **kw)


def test_comparaison_complete_sur_faux_runs(faux_runs, tmp_path, monkeypatch):
    def interdit(*a, **k):
        raise AssertionError("comparaison.generer (v1, graine 42) ne doit jamais être appelé")
    monkeypatch.setattr(cp, "generer", interdit)
    r = _comparer(faux_runs, tmp_path)
    sortie = tmp_path / "sortie"
    for f in ("metriques_par_seed.csv", "synthese_moyenne_ecart_type.csv", "violations_par_regle.csv",
              "sigma_par_variable.csv", "instrumentation_runs.csv", "resume.md", "modeles_manquants.csv"):
        assert (sortie / f).is_file(), f
    assert all(p.is_file() and p.stat().st_size > 5000 for p in r["figures"]) and len(r["figures"]) == 4
    m = r["metriques"]
    assert set(m["modele"]) == {"A", "B", "C_proj", "B_recon"}
    # λ_cls retenu = 0 : C_aux et C_proj_aux sans objet ; seed 43 absente pour B, C_proj, B_recon
    absents = r["manquants"]
    assert set(absents[absents["raison"].str.startswith("sans objet")]["modele"]) == {"C_aux", "C_proj_aux"}
    assert {(x.modele, x.seed) for x in absents.itertuples() if not x.raison.startswith("sans objet")} >= {("B", 43)}
    # chaque mesure demandée existe, par classe rare, avant ET après réparation
    for classe in cf.CLASSES_RARES:
        mc = set(m[m["classe"] == classe]["metrique"])
        for base in ("fidelite_rf", "fidelite_rf_naturelle", "diversite", "quasi_copies", "copies_exactes",
                     "dcr_mediane"):
            assert {f"{base}_avant", f"{base}_apres"} <= mc, (classe, base)
        assert {"viol_taux_egalites_imposees", "viol_gt10_egalites_imposees", "viol_exces_median_surveiller",
                "iat_taux_any", "apres_reparation_taux_imposees_144"} <= mc
        for regle in regles_a_surveiller():                  # les 2 règles « à surveiller » sont mesurées une à une
            assert f"viol_taux_surveiller[{regle[4:]}]" in mc
    assert not m[(m["modele"] != "B_recon") & m["metrique"].str.startswith("taux_bornes")].shape[0]
    assert "taux_bornes_max" in set(m[m["modele"] == "B_recon"]["metrique"])
    assert (m[m["metrique"].str.startswith("fidelite")]["valeur"].between(0, 1)).all()
    pr = r["par_regle"]
    assert {"imposee", "a_surveiller", "ecartee"} <= set(pr["statut"]) and set(pr["classe"]) >= {cf.TOUTES, "Bot"}


def test_egalites_exactes_avec_reconstruction_et_graine_unique_identique(faux_runs, tmp_path):
    r = _comparer(faux_runs, tmp_path, seeds=(42,))
    m = r["metriques"]
    g = lambda mod, met: m[(m["modele"] == mod) & (m["classe"] == "Bot") & (m["metrique"] == met)]["valeur"].iloc[0]
    # B_recon impose les 3 égalités : bien moins de violations de plus de 10 % que B
    assert g("B_recon", "viol_gt10_egalites_imposees") <= g("B", "viol_gt10_egalites_imposees")
    assert g("B_recon", "taux_bornes_max") >= 0.0


def test_moyenne_ecart_type_deux_graines_et_graine_unique(faux_runs, tmp_path):
    r = _comparer(faux_runs, tmp_path)
    s, m = r["synthese"], r["metriques"]
    a = s[(s["modele"] == "A") & (s["classe"] == "Bot") & (s["metrique"] == "fidelite_rf_avant")].iloc[0]
    v = m[(m["modele"] == "A") & (m["classe"] == "Bot") & (m["metrique"] == "fidelite_rf_avant")]["valeur"].to_numpy()
    assert a["n_seeds"] == 2 and a["moyenne"] == pytest.approx(v.mean()) and a["ecart_type"] == pytest.approx(v.std(ddof=1))
    b = s[(s["modele"] == "B") & (s["classe"] == "Bot") & (s["metrique"] == "fidelite_rf_avant")].iloc[0]
    assert b["n_seeds"] == 1 and np.isnan(b["ecart_type"])
    assert "seed unique" in (tmp_path / "sortie" / "resume.md").read_text(encoding="utf-8")


def test_instrumentation_lue_dans_les_runs_et_empreinte_controlee(faux_runs, tmp_path):
    racine, ref, empreinte, choix = faux_runs
    i = cf.lire_instrumentation(racine / cl.nom_run_a(42), empreinte=empreinte)
    resume = json.loads((racine / cl.nom_run_a(42) / "run_summary.json").read_text())
    assert i["temps_s"] == resume["timing"]["elapsed_seconds_total"]
    assert i["parametres_generateur"] == resume["trainable_parameters"]["generator"] > 0
    assert i["memoire_gpu_pic_alloue_mio"] is None and i["critic_updates"] == 20 and i["generator_updates"] == 4
    with pytest.raises(ValueError, match="empreinte"):                   # empreinte de référence P3 ≠ mini-données
        cf.lire_instrumentation(racine / cl.nom_run_a(42))
    assert cf.lire_instrumentation(racine / va.nom_run("B_recon", 42), empreinte=empreinte)["reconstruction"] is True
    assert cf.lire_instrumentation(racine / va.nom_run("C_proj", 42), empreinte=empreinte)["critique"] == "projection"


def test_candidats_cls_mesures_en_seed_42_meme_si_lambda_retenu_nul(faux_runs, tmp_path):
    racine = faux_runs[0]
    assert {k: v.name for k, v in cf.runs_candidats_cls(42, racine).items()} == {
        "C_aux_l0p1": cc.nom_run_cls(0.1, 42), "C_aux_l0p5": cc.nom_run_cls(0.5, 42), "C_aux_l1p0": cc.nom_run_cls(1.0, 42)}
    assert cf.runs_candidats_cls(43, racine) == {}
    r = _comparer(faux_runs, tmp_path, seeds=(42,))          # runs de la tâche 5 absents du faux dossier : signalés, pas d'erreur
    absents = r["manquants"]
    assert {"C_aux_l0p1", "C_aux_l0p5", "C_aux_l1p0"} <= set(absents["modele"])
    assert all(m in cf.NOMS_AFFICHES and "non retenu" in cf.NOMS_AFFICHES[m] for m in cf.CANDIDATS_CLS)


def test_choix_manquants_ou_nuls(tmp_path):
    p, c = _choix(tmp_path, lam_plaus=0.0, lam_cls=0.5)
    runs = cf.runs_par_modele(42, tmp_path, choix_plaus=p, choix_cls=c)
    assert runs["B"] is None and runs["C_aux"].name == cc.nom_run_cls(0.5, 42)
    assert runs["C_proj_aux"].name == va.nom_run("C_proj_aux", 42)
    with pytest.raises(FileNotFoundError, match="tâche 3"):
        cf.runs_par_modele(42, tmp_path, choix_plaus=tmp_path / "absent.json", choix_cls=c)


# ----------------------------------------------------------------------------
# Formules (données écrites à la main)
# ----------------------------------------------------------------------------
def test_exces_relatif_et_groupes():
    df = pd.DataFrame({"a": [10.0, 5.0, 0.0], "b": [10.0, 1.0, 0.0], "c": [2.0, 2.0, 0.0]})
    np.testing.assert_allclose(cf.exces_relatif(df, "le", ["a", "b"]), [0.0, 4.0 / 2.0, 0.0])
    np.testing.assert_allclose(cf.exces_relatif(df, "sq", ["a", "c"]), [6.0 / 5.0, 1.0 / 5.0, 0.0])
    np.testing.assert_allclose(cf.exces_relatif(df, "prod", ["a", "b", "c"]), [10.0 / 21.0, 3.0 / 3.0, 0.0])
    schema = json.loads((ARTEFACTS / "feature_schema.json").read_text(encoding="utf-8"))
    g = cf.groupes_regles(schema)
    assert (len(g["egalites_imposees"]), len(g["inegalites_imposees"]), len(g["surveiller"])) == (3, 31, 2)


def test_rapport_sigma_nan_pour_variable_constante():
    train = pd.DataFrame({"x": [0.0, 1.0, 0.0, 1.0], "k": 0.5, "label": "Bot"})
    gen = pd.DataFrame({"x": [0.0, 2.0, 0.0, 2.0], "k": 0.5, "label": "Bot"})
    r = cf.rapport_sigma(gen, train, ["x", "k"], "Bot")
    assert r[0] == pytest.approx(2.0) and np.isnan(r[1])


def test_graine_de_generation_par_defaut_est_4242():
    import inspect
    assert inspect.signature(mg.generer_protocole).parameters["seed"].default == 4242 == mg.SEED_GENERATION
