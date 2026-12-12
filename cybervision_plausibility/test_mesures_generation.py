"""Tests du module partagé de fidélité RF et de diversité (tâches 5 et 8)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

import mesures_generation as mg

VARS = ["v0", "v1", "const"]


class _Juge:
    """Forêt factice : prédit la classe selon le signe de v0."""
    def predict(self, x):
        return np.where(x[:, 0] > 0, "Bot", "BENIGN")


def _df(label, v0, n=None):
    v0 = np.asarray(v0, dtype=np.float32)
    return pd.DataFrame({"v0": v0, "v1": v0 * 2, "const": 0.5, "label": label})


def test_fidelite_est_la_part_reconnue_par_classe():
    g = pd.concat([_df("Bot", [1, 1, 1, -1]), _df("PortScan", [-1, -1])], ignore_index=True)
    f = mg.fidelite_rf(_Juge(), g, VARS, classes=("Bot", "PortScan"))
    assert f == {"Bot": 0.75, "PortScan": 0.0}


def test_diversite_ratio_ecart_type_sur_variables_utiles():
    reel = pd.concat([_df("Bot", [-1, 1, -1, 1]), _df("PortScan", [-1, 1])], ignore_index=True)
    g = pd.concat([_df("Bot", [-0.5, 0.5, -0.5, 0.5]), _df("PortScan", [-1, 1])], ignore_index=True)
    d = mg.diversite(g, reel, VARS, classes=("Bot", "PortScan"))
    assert d["Bot"] == pytest.approx(0.5) and d["PortScan"] == pytest.approx(1.0)   # « const » (σ réel = 0) ignorée


def test_mesurer_moyennes_simples_et_parametres():
    reel = pd.concat([_df(c, [-1, 1, -1, 1]) for c in mg.CLASSES_RARES], ignore_index=True)
    g = pd.concat([_df("Bot", [1, 1]), _df("PortScan", [1, -1]), _df("DoS Slowhttptest", [-1, -1])], ignore_index=True)
    m = mg.mesurer(_Juge(), g, reel, VARS)
    assert m["rappel_rare_moyen"] == pytest.approx((1.0 + 0.0 + 0.0) / 3)
    assert m["seed_generation"] == 4242 and (m["n_par_classe_rare"], m["n_par_autre_classe"]) == (5000, 1000)


def test_generation_reproductible_seed_4242_et_effectifs():
    from entrainement import construire_modeles
    from test_entrainement import CONFIG
    generateur, _ = construire_modeles(CONFIG)
    generateur.eval()
    variables = [f"f{i}" for i in range(63)]
    labels = {"BENIGN": 0, "Bot": 1, "PortScan": 2}
    G = lambda: generateur
    a = mg.generer_protocole(G(), 16, labels, variables, n_rare=7, n_autre=3)
    b = mg.generer_protocole(G(), 16, labels, variables, n_rare=7, n_autre=3)
    pd.testing.assert_frame_equal(a, b)
    assert a["label"].value_counts().to_dict() == {"Bot": 7, "PortScan": 7, "BENIGN": 3}
    assert not a.equals(mg.generer_protocole(G(), 16, labels, variables, seed=1, n_rare=7, n_autre=3))
    assert mg.SEED_GENERATION == 4242
