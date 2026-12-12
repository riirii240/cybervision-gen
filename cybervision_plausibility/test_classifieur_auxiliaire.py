"""Tests de la tâche 4 : classifieur auxiliaire gelé (données artificielles, aucune donnée réelle)."""
from __future__ import annotations

import numpy as np
import pytest
import torch

import classifieur_auxiliaire as ca
from entrainement import fabrique_pertes_g

NOMS = [f"c{i}" for i in range(4)]


def _donnees(n=400, graine=0):
    rng = np.random.default_rng(graine)
    y = np.repeat(np.arange(4), n // 4)
    centres = rng.uniform(-0.8, 0.8, size=(4, 63))
    x = np.clip(centres[y] + rng.normal(0, 0.05, size=(len(y), 63)), -1, 1).astype(np.float32)
    return x, y.astype(np.int64)


@pytest.fixture(scope="module")
def entraine(tmp_path_factory):
    x, y = _donnees()
    xv, yv = _donnees(120, 1)
    modele, infos = ca.entrainer(x, y, xv, yv, NOMS, pas=60, tous_les=20, batch=64)
    dossier = tmp_path_factory.mktemp("clf")
    meta = ca.sauvegarder(modele, infos, dossier, {"test_lu": False})
    return modele, infos, dossier, meta


def test_gele_eval_et_aucun_gradient(entraine):
    modele, _, _, meta = entraine
    assert ca.est_gele(modele) and meta["gele"] is True
    assert not modele.training and all(not m.training for m in modele.modules())
    assert all(not p.requires_grad for p in modele.parameters())
    # une perte calculée à travers le classifieur ne remplit aucun .grad de ses paramètres
    entree = torch.zeros(8, 63, requires_grad=True)
    torch.nn.functional.cross_entropy(modele(entree), torch.zeros(8, dtype=torch.long)).backward()
    assert all(p.grad is None for p in modele.parameters())
    assert entree.grad is not None and entree.grad.abs().sum() > 0     # le gradient atteint le générateur


def test_sha256_enregistre_et_verifie(entraine):
    _, _, dossier, meta = entraine
    assert meta["sha256"] == ca.sha256_fichier(dossier / ca.NOM_POIDS)
    charge = ca.charger(dossier)
    assert ca.est_gele(charge)
    with pytest.raises(RuntimeError, match="SHA-256"):
        ca.charger(dossier, "0" * 64)
    (dossier / ca.NOM_POIDS).write_bytes((dossier / ca.NOM_POIDS).read_bytes() + b"x")
    with pytest.raises(RuntimeError, match="SHA-256"):
        ca.charger(dossier)


def test_selection_sur_validation_et_metriques_par_classe(entraine):
    _, infos, _, meta = entraine
    h = infos["historique"]
    assert infos["pas_retenu"] == max(h, key=lambda r: (r["val_rappel_moyen"], -r["pas"]))["pas"]
    assert set(meta["validation"]["par_classe"]) == set(NOMS)
    assert all(set(v) == {"precision", "rappel", "f1", "effectif"} for v in meta["validation"]["par_classe"].values())
    assert meta["test_lu"] is False


def test_different_de_la_foret_de_fidelite(entraine):
    modele, _, _, meta = entraine
    from sklearn.ensemble import RandomForestClassifier
    assert isinstance(modele, torch.nn.Module) and not isinstance(modele, RandomForestClassifier)
    assert meta["famille"].startswith("MLP")


def test_refuse_le_split_test(tmp_path):
    with pytest.raises(ValueError, match="test"):
        ca.charger_xy(tmp_path / "test_scaled.parquet", ["a"], {"x": 0})


def test_perte_generateur(entraine):
    _, _, dossier, _ = entraine
    assert ca.fabrique_perte_classification({}) is None
    assert ca.fabrique_perte_classification({"classification_auxiliaire": {"lambda": 0.0}}) is None
    # le dossier a été corrompu par le test précédent : on réentraîne un petit modèle
    x, y = _donnees(); xv, yv = _donnees(80, 1)
    m, i = ca.entrainer(x, y, xv, yv, NOMS, pas=40, tous_les=20, batch=64)
    d = dossier / "neuf"
    ca.sauvegarder(m, i, d, {})
    cfg = {"classification_auxiliaire": {"lambda": 0.5, "dossier": str(d)}}
    terme = fabrique_pertes_g(cfg)
    gen = torch.zeros(16, 63, requires_grad=True)
    labels = torch.arange(16) % 4
    valeur, details = terme(gen, labels)
    ce = torch.nn.functional.cross_entropy(m(gen), labels)
    assert float(valeur) == pytest.approx(0.5 * float(ce), rel=1e-6)
    assert set(details) == {"perte_cls", "cls_exactitude_g"}
    valeur.backward()
    assert gen.grad.abs().sum() > 0
    assert fabrique_pertes_g({"plausibilite": {"lambda": 0.0}}) is None
