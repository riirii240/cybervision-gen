"""Tests de la tâche 2 (v2) : les variantes P3 passent par le runner de P2.

Le test principal prouve qu'avec λ = 0 et le critique de P2, un run P3 est bit à bit
le modèle A de P2 (mêmes poids, mêmes pertes, même empreinte de validation).
Données artificielles écrites dans un dossier temporaire (aucune donnée réelle lue).

Lancer depuis la racine de la repo :
    python -m pytest -q cybervision_plausibility
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from contraintes import ARTEFACTS
from critique_projection import CritiqueProjection
from cybervision_gan.experiments.runner import run_experiment
from cybervision_gan.training.gradient_penalty import gradient_penalty
from entrainement import CONFIGS, RACINE, charger_config, construire_modeles, lancer

C2 = RACINE / "cybervision_gan" / "configs" / "model_a_calibration_small.yaml"

# Petite configuration de modèle (utilisée aussi par test_comparaison.py)
CONFIG = {
    "project": {"seed": 42},
    "model": {"latent_dim": 16, "n_classes": 11, "n_features": 63, "embedding_dim": 8,
              "generator_hidden_dims": [32, 32], "critic_hidden_dims": [32, 32]},
    "training": {"epochs": 1, "batch_size": 32, "n_critic": 5, "gp_weight": 10.0,
                 "lr_g": 1e-4, "lr_c": 1e-4, "betas": [0.0, 0.9], "num_workers": 0,
                 "checkpoint_every": 0, "validation_batches": 2, "smoke_batches": 10},
    "device": "cpu",
}


# ----------------------------------------------------------------------------
# Mini « C2 » : même structure que la config commune, données synthétiques
# ----------------------------------------------------------------------------
@pytest.fixture
def mini_c2(tmp_path):
    """Config P2 réduite + parquet train/val synthétiques ; renvoie (chemin config P2, dossier)."""
    variables = json.loads((ARTEFACTS / "matrix_layout.json").read_text(encoding="utf-8"))["features"]
    classes = list(json.loads((ARTEFACTS / "label_encoding.json").read_text(encoding="utf-8")))
    rng = np.random.default_rng(0)
    donnees = tmp_path / "processed"
    donnees.mkdir()
    for nom, n in (("train_scaled", 40), ("val_scaled", 12)):
        df = pd.DataFrame(rng.uniform(-1, 1, size=(n * len(classes), len(variables))).astype(np.float32),
                          columns=variables)
        df["label"] = np.repeat(classes, n)
        df.to_parquet(donnees / f"{nom}.parquet")
    config = yaml.safe_load(C2.read_text(encoding="utf-8"))
    config["paths"] = {"processed_dir": str(donnees), "artifacts_dir": str(ARTEFACTS)}
    config["model"].update(latent_dim=16, embedding_dim=8, generator_hidden_dims=[32, 32],
                           critic_hidden_dims=[32, 16])
    config["training"].update(batch_size=32, num_workers=0, critic_updates_budget=20,
                              loss_log_interval_updates=10, log_interval_updates=10,
                              checkpoint_interval_updates=10)
    config["validation"].update(samples_per_class=8, batch_size=32, interval_critic_updates=10)
    config["device"] = "cpu"
    chemin = tmp_path / "mini_c2.yaml"
    chemin.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return chemin, tmp_path


def _config_p3(dossier, parent, **surcharges) -> str:
    chemin = dossier / f"p3_{len(list(dossier.glob('p3_*.yaml')))}.yaml"
    chemin.write_text(yaml.safe_dump({"herite_de": str(parent), **surcharges}), encoding="utf-8")
    return chemin


def _etat(run_dir):
    return torch.load(run_dir / "checkpoints" / "latest.pt", map_location="cpu", weights_only=False)


def _metriques(run_dir):
    return json.loads((run_dir / "checkpoints" / "training_metrics.json").read_text(encoding="utf-8"))


def _memes_poids(a: dict, b: dict) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


# ----------------------------------------------------------------------------
def test_lambda_0_bit_a_bit_identique_au_modele_A_de_p2(mini_c2):
    parent, dossier = mini_c2
    run_p2 = run_experiment(parent, run_root=dossier / "p2", run_name="A")
    run_p3 = lancer(_config_p3(dossier, parent, plausibilite={"lambda": 0.0}),
                    run_root=dossier / "p3", run_name="A")
    p2, p3 = _etat(run_p2), _etat(run_p3)
    assert p3["critic_updates"] == p2["critic_updates"] == 20             # budget atteint
    assert p3["generator_updates"] == p2["generator_updates"] == 20 // 5   # budget / n_critic
    assert _memes_poids(p3["generator"], p2["generator"])
    assert _memes_poids(p3["critic"], p2["critic"])
    assert _metriques(run_p3) == _metriques(run_p2)
    bilan = json.loads((run_p3 / "p3_validation.json").read_text(encoding="utf-8"))
    empreinte_p2 = json.loads((run_p2 / "validation_protocol.json").read_text(encoding="utf-8"))
    assert bilan["validation_protocol_sha256"] == empreinte_p2["fingerprint_sha256"]
    assert bilan["val_distribution_distance"] == pytest.approx(p2["history"][-1]["val_distribution_distance"])


def test_lambda_positif_change_g_et_journalise_la_penalite(mini_c2):
    parent, dossier = mini_c2
    run_a = lancer(_config_p3(dossier, parent), run_root=dossier / "runs", run_name="A")
    run_b = lancer(_config_p3(dossier, parent, plausibilite={"lambda": 0.1}), lambda_plaus=1.0,
                   run_root=dossier / "runs", run_name="B")
    assert not _memes_poids(_etat(run_b)["generator"], _etat(run_a)["generator"])
    config_b = yaml.safe_load((run_b / "config_effective.yaml").read_text(encoding="utf-8"))
    assert config_b["plausibilite"]["lambda"] == 1.0                      # surcharge --lambda
    lignes_g = [r for r in _metriques(run_b) if r["generator_observations"]]
    assert lignes_g and all(r["penalite_plausibilite"] > 0 for r in lignes_g)
    assert {"penalite_positivite", "penalite_ordre", "penalite_relation",
            "penalite_entier", "penalite_binaire"} <= set(lignes_g[0])
    assert "penalite_plausibilite" not in _metriques(run_a)[0]
    bilan_a, bilan_b = (json.loads((r / "p3_validation.json").read_text(encoding="utf-8")) for r in (run_a, run_b))
    assert bilan_a["validation_protocol_sha256"] == bilan_b["validation_protocol_sha256"]
    assert bilan_b["penalite_plausibilite"] > 0 and bilan_b["plausibilite_lambda"] == 1.0
    assert (run_b / "figures" / "p3_penalite.png").is_file()
    assert not (run_a / "figures" / "p3_penalite.png").exists()


def test_instrumentation_enregistree_pour_chaque_run_p3(mini_c2):
    """Temps, mémoire GPU (None sur CPU), paramètres et courbes : fournis par le runner de P2."""
    parent, dossier = mini_c2
    for nom, surcharges in (("B", {"plausibilite": {"lambda": 0.1}}),
                            ("C", {"model": {"critique": "projection"}, "plausibilite": {"lambda": 0.1}})):
        run = lancer(_config_p3(dossier, parent, **surcharges), run_root=dossier / "runs", run_name=nom)
        resume = json.loads((run / "run_summary.json").read_text(encoding="utf-8"))
        assert resume["status"] == "completed"
        assert resume["timing"]["elapsed_seconds_total"] > 0
        assert set(resume["cuda_memory_bytes"]) == {"peak_allocated", "peak_reserved"}
        assert resume["trainable_parameters"]["generator"] > 0 and resume["trainable_parameters"]["critic"] > 0
        assert resume["counters"]["critic_updates"] == resume["counters"]["critic_updates_budget"] == 20
        assert (run / "figures" / "training_curves.png").is_file()
        assert (run / "figures" / "p3_penalite.png").is_file()


def test_modele_C_proj_utilise_la_projection(mini_c2):
    parent, dossier = mini_c2
    run_c = lancer(_config_p3(dossier, parent, model={"critique": "projection"},
                              plausibilite={"lambda": 0.1}), run_root=dossier / "runs", run_name="C")
    etat = _etat(run_c)
    assert "signature.weight" in etat["critic"]                           # e(y) de la projection
    resume = json.loads((run_c / "run_summary.json").read_text(encoding="utf-8"))
    assert resume["status"] == "completed"
    config = yaml.safe_load((run_c / "config_effective.yaml").read_text(encoding="utf-8"))
    _, critique = construire_modeles(config)                              # rechargeable
    assert isinstance(critique, CritiqueProjection)
    critique.load_state_dict(etat["critic"])
    assert all(np.isfinite(r["critic_loss"]) for r in _metriques(run_c))


def test_reprise_d_un_run_p3(mini_c2):
    parent, dossier = mini_c2
    config = _config_p3(dossier, parent, plausibilite={"lambda": 0.1})
    run = lancer(config, run_root=dossier / "runs", run_name="B", critic_updates=10)
    with pytest.raises(ValueError, match="config_effective"):
        lancer(config, resume_run=run)
    lancer(resume_run=run)                                               # budget déjà atteint : rien à refaire
    assert _etat(run)["critic_updates"] == 10


# ----------------------------------------------------------------------------
# Configurations P3 réelles : héritées de C2 sans changer budget ni validation
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("nom", ["B_c2.yaml", "C_proj_c2.yaml"])
def test_configs_p3_heritent_de_c2(nom):
    c2 = yaml.safe_load(C2.read_text(encoding="utf-8"))
    config = charger_config(CONFIGS / nom)
    for section in ("paths", "training", "validation"):
        assert config[section] == c2[section], section
    assert config["project"]["seed"] == c2["project"]["seed"] == 42
    assert config["training"]["critic_updates_budget"] == 10000
    assert {k: v for k, v in config["model"].items() if k != "critique"} == c2["model"]
    assert config["model"].get("critique", "concat") == ("projection" if nom.startswith("C_proj") else "concat")


def test_config_p3_ne_peut_pas_changer_budget_ni_validation(tmp_path):
    for section in ({"training": {"critic_updates_budget": 5}}, {"validation": {"seed": 1}}):
        with pytest.raises(ValueError, match="ne doit pas changer"):
            charger_config(_config_p3(tmp_path, C2, **section))


# ----------------------------------------------------------------------------
# Critique à projection (modèle C)
# ----------------------------------------------------------------------------
def test_critique_projection_forme_et_gradient_penalty():
    critique = CritiqueProjection(n_classes=11, n_features=63, hidden_dims=(32, 16))
    x_reel, x_faux = torch.randn(8, 63), torch.randn(8, 63)
    labels = torch.arange(8) % 11
    notes = critique(x_reel, labels)
    assert notes.shape == (8,)
    assert not any(isinstance(m, torch.nn.Sigmoid) for m in critique.modules())
    gp = gradient_penalty(critique, x_reel, x_faux, labels)
    assert gp.ndim == 0 and torch.isfinite(gp) and gp.item() >= 0
    gp.backward()
    assert all(torch.isfinite(p.grad).all() for p in critique.parameters() if p.grad is not None)


def test_critique_projection_tient_compte_de_la_classe():
    """Même connexion, classe différente -> note différente : la classe ne peut pas être ignorée."""
    torch.manual_seed(0)
    critique = CritiqueProjection(n_classes=11, n_features=63, hidden_dims=(32, 16))
    with torch.no_grad():
        critique.signature.weight.normal_()          # signatures distinctes (comme après entraînement)
    x = torch.randn(1, 63).repeat(11, 1)
    notes = critique(x, torch.arange(11))
    assert notes.unique().numel() == 11
