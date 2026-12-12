"""Tests des outils : empreintes des données et plan B (données synthétiques uniquement).

Le plan B n'est PAS lancé sur les checkpoints de P2 ici.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import yaml

from cybervision_gan.experiments.runner import run_experiment
from entrainement import protocole_validation
from outils.empreinte_donnees import empreintes
from outils.reevaluer_reference_p2 import (
    REFERENCES, evaluer_reference, sha256_fichier, verifier_condition_ordre_seul,
)
from penalites import PenalitesPlausibilite
from test_entrainement import mini_c2  # noqa: F401  (fixture)

VARIABLES = ["a", "b", "c"]


def _parquet(tmp_path, nom, df):
    chemin = tmp_path / nom
    df.to_parquet(chemin, index=False)
    return chemin


@pytest.fixture
def donnees(tmp_path):
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.uniform(-1, 1, size=(50, 3)).astype(np.float32), columns=VARIABLES)
    df.insert(0, "label", np.repeat(["X", "Y"], 25))
    df.insert(0, "row_uid", rng.permutation(1000)[:50])
    return df


def test_empreintes_separent_ordre_et_contenu(tmp_path, donnees):
    ref = empreintes(_parquet(tmp_path, "ref.parquet", donnees), VARIABLES)
    melange = empreintes(_parquet(tmp_path, "melange.parquet", donnees.sample(frac=1, random_state=1)), VARIABLES)
    assert melange["ordre_row_uid"] != ref["ordre_row_uid"]
    assert melange["contenu_valeurs_triees_par_row_uid"] == ref["contenu_valeurs_triees_par_row_uid"]
    assert melange["contenu_labels_tries_par_row_uid"] == ref["contenu_labels_tries_par_row_uid"]
    modifie = donnees.copy()
    modifie.loc[3, "b"] += np.float32(1e-6)
    autre = empreintes(_parquet(tmp_path, "modifie.parquet", modifie), VARIABLES)
    assert autre["contenu_valeurs_triees_par_row_uid"] != ref["contenu_valeurs_triees_par_row_uid"]
    assert ref["lignes"] == 50 and ref["row_uid_uniques"]


def test_condition_ordre_seul(tmp_path, donnees):
    chemin = _parquet(tmp_path, "val.parquet", donnees)
    nous = empreintes(chemin, VARIABLES)
    valeurs, labels = nous["contenu_valeurs_triees_par_row_uid"], nous["contenu_labels_tries_par_row_uid"]
    ok = verifier_condition_ordre_seul(valeurs, labels, chemin, VARIABLES, sans_condition=False)
    assert ok["condition_ordre_seul"] == "vérifiée"
    with pytest.raises(SystemExit, match="VALEURS"):
        verifier_condition_ordre_seul("0" * 64, labels, chemin, VARIABLES, sans_condition=False)
    with pytest.raises(SystemExit, match="non vérifiable"):
        verifier_condition_ordre_seul(None, None, chemin, VARIABLES, sans_condition=False)
    explo = verifier_condition_ordre_seul(None, None, chemin, VARIABLES, sans_condition=True)
    assert explo["condition_ordre_seul"] == "non vérifiée"


def test_reevaluation_retrouve_la_distance_du_runner(mini_c2):
    """Sur le protocole du run lui-même, la réévaluation redonne exactement la distance enregistrée."""
    parent, dossier = mini_c2
    run = run_experiment(parent, run_root=dossier / "p2", run_name="A")
    config = yaml.safe_load(parent.read_text(encoding="utf-8"))
    latest = run / "checkpoints" / "latest.pt"
    ligne = evaluer_reference(latest, sha256_fichier(latest), config, protocole_validation(config),
                              PenalitesPlausibilite.depuis_fichiers())
    assert ligne["val_distribution_distance"] == ligne["distance_publiee_p2"]
    empreinte_run = json.loads((run / "validation_protocol.json").read_text(encoding="utf-8"))["fingerprint_sha256"]
    assert ligne["validation_protocol_sha256"] == ligne["empreinte_validation_p2"] == empreinte_run
    assert ligne["critic_updates"] == 20 and ligne["generator_updates"] == 4
    assert ligne["penalite_plausibilite"] > 0


def test_reevaluation_refuse_sha_config_ou_budget_incorrects(mini_c2):
    parent, dossier = mini_c2
    run = run_experiment(parent, run_root=dossier / "p2", run_name="A")
    config = yaml.safe_load(parent.read_text(encoding="utf-8"))
    latest, protocole = run / "checkpoints" / "latest.pt", protocole_validation(config)
    penalites = PenalitesPlausibilite.depuis_fichiers()
    with pytest.raises(ValueError, match="SHA-256"):
        evaluer_reference(latest, "0" * 64, config, protocole, penalites)
    autre = json.loads(json.dumps(config))
    autre["validation"]["seed"] += 1
    with pytest.raises(ValueError, match="validation"):
        evaluer_reference(latest, None, autre, protocole, penalites)
    autre = json.loads(json.dumps(config))
    autre["model"]["latent_dim"] += 1
    with pytest.raises(ValueError, match="model"):
        evaluer_reference(latest, None, autre, protocole, penalites)


def test_references_p2_declarees():
    assert sorted(REFERENCES) == [42, 43]
    assert {r[1][:8] for r in REFERENCES.values()} == {"652fabe6", "60082ca7"}
    assert [r[2] for r in REFERENCES.values()] == [0.10477, 0.11376]
