"""Tests des mesures du régime réduit (DCR / copies contre le train de la fraction), sur de faux runs."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

import mesures_generation as mg
import mesures_regime_reduit as mrr
import regime_reduit as rr
import comparaison_finale as cf
from contraintes import ARTEFACTS
from cvgen_data.scaling import FlowScaler
from entrainement import lancer
from test_entrainement import _config_p3, mini_c2  # noqa: F401  (fixture)


@pytest.fixture
def faux(mini_c2):
    parent, dossier = mini_c2
    racine = dossier / "runs"
    train = pd.read_parquet(dossier / "processed" / "train_scaled.parquet")
    val = pd.read_parquet(dossier / "processed" / "val_scaled.parquet")
    # fraction 1 % : sous-ensemble du train (8 flux par classe) ; mêmes données de validation
    reduit = train.groupby("label").head(8)
    dossier_frac = dossier / "reduced" / "frac0p01"
    dossier_frac.mkdir(parents=True)
    reduit.to_parquet(dossier_frac / "train_scaled.parquet")
    val.to_parquet(dossier_frac / "val_scaled.parquet")                   # le runner lit les deux fichiers du dossier
    def faire(nom, seed, processed, **cfg):
        c = _config_p3(dossier, parent, **cfg)
        return lancer(c, run_root=racine, run_name=nom, seed=seed,
                      surcharges={"paths": {"processed_dir": str(processed)}})
    for fraction, processed in ((None, dossier / "processed"), (0.01, dossier_frac)):
        faire(rr.nom_run("A", 42, fraction), 42, processed)
        faire(rr.nom_run("C_proj", 42, fraction), 42, processed, plausibilite={"lambda": 0.1},
              model={"critique": "projection"})
    variables = json.loads((ARTEFACTS / "matrix_layout.json").read_text(encoding="utf-8"))["features"]
    scaler = FlowScaler.from_json(str(ARTEFACTS / "scaler.json"))
    raw = scaler.inverse_transform(train[variables])
    raw["label"] = train["label"].to_numpy()
    ref = cf.Reference(
        schema=json.loads((ARTEFACTS / "feature_schema.json").read_text(encoding="utf-8")),
        labels=json.loads((ARTEFACTS / "label_encoding.json").read_text(encoding="utf-8")), variables=variables,
        train_raw=raw, train_scaled=train, scaler=scaler,
        tau=json.loads((ARTEFACTS / "nn_thresholds.json").read_text(encoding="utf-8"))["tau_per_class"],
        juge_equilibre=mg.entrainer_juge(train, variables),
        juge_naturel=cf.entrainer_juge_naturel(train, variables, n_arbres=10), val_scaled=val)
    return racine, ref, dossier


def test_mesures_regime_reduit_dcr_contre_le_train_de_la_fraction(faux, tmp_path):
    racine, ref, dossier = faux
    r = mrr.mesurer_regime_reduit(ref, variante="C_proj", run_root=racine, sortie=tmp_path / "s", donnees=dossier,
                                  fractions=(0.01, 0.05), n_rare=60, n_autre=20)
    m = r["metriques"]
    assert set(m["fraction"]) == {"plein", "frac0p01"} and set(m["modele"]) == {"A", "C_proj"}
    assert {x["fraction"] for x in r["manquants"]} == {0.05}                        # runs absents listés, pas inventés
    for classe in mg.CLASSES_RARES:
        v = m[(m["classe"] == classe) & (m["fraction"] == "frac0p01") & (m["modele"] == "A")]["metrique"]
        assert {"dcr_mediane_avant", "dcr_mediane_apres", "copies_exactes_avant", "quasi_copies_avant"} <= set(v)
    rep = r["reperes"]["frac0p01"]["Bot"]
    assert rep["n_train_reduit"] == 8 and rep["dcr_mediane_validation_reelle"] > 0
    assert rr.etiquette(0.01) == "frac0p01"
    texte = (tmp_path / "s" / "resume.md").read_text(encoding="utf-8")
    assert "fraction 1 %" in texte and "flux réels de validation" in texte
    for f in ("metriques_par_run.csv", "reperes_validation_reelle.json", "runs_manquants.csv"):
        assert (tmp_path / "s" / f).is_file()


def test_la_dcr_est_mesuree_contre_le_train_reduit_pas_le_train_complet(faux, tmp_path):
    racine, ref, dossier = faux
    reduit = pd.read_parquet(dossier / "reduced" / "frac0p01" / "train_scaled.parquet")
    r = mrr.reference_fraction(ref, reduit)
    assert len(r.train_scaled) == len(reduit) < len(ref.train_scaled)
    assert r.juge_equilibre is ref.juge_equilibre                                   # juge = forêt du train complet
    # un flux identique à un flux du train réduit a une DCR nulle ; vers un autre train, non
    classe = "Bot"
    copie = reduit[reduit["label"] == classe].head(3)
    rep = mrr.repere_naturel(copie, reduit, ref.variables, ref.tau, classes=(classe,))
    assert rep[classe]["dcr_mediane_validation_reelle"] == pytest.approx(0.0, abs=1e-5)
