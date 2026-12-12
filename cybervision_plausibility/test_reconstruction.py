"""Tests de la tâche 7 : couche de reconstruction des variables dépendantes (B_recon). CPU, aucune donnée réelle."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from contraintes import ARTEFACTS, CONTRAINTES, regles_imposees
from cybervision_gan.models.generator import Generator
from entrainement import CONFIGS, charger_config, construire_modeles, lancer
from cvgen_data.constraints import check_rows  # noqa: E402  (chemin ajouté par entrainement)
from reconstruction import (CoucheReconstruction, GenerateurReconstruit, avec_reconstruction,
                            regles_reconstruites)
from test_entrainement import _config_p3, _etat, mini_c2  # noqa: F401  (fixture)

SCHEMA = json.loads((ARTEFACTS / "feature_schema.json").read_text(encoding="utf-8"))
SCALER = json.loads((ARTEFACTS / "scaler.json").read_text(encoding="utf-8"))
VARIABLES = SCALER["features"]
COL = {v: i for i, v in enumerate(VARIABLES)}
DEPENDANTES = ["total_length_of_fwd_packets", "total_length_of_bwd_packets", "packet_length_variance"]
INDEPENDANTES = ["total_fwd_packets", "fwd_packet_length_mean", "total_backward_packets",
                 "bwd_packet_length_mean", "packet_length_std"]


@pytest.fixture(scope="module")
def couche():
    return CoucheReconstruction.depuis_fichiers()


def _y(n=2000, graine=0, amplitude=0.6):
    g = torch.Generator().manual_seed(graine)
    return (torch.rand(n, 63, generator=g) * 2 - 1) * amplitude


# ----------------------------------------------------------------------------
# Relations reconstruites / écartées (documentation vérifiée par test)
# ----------------------------------------------------------------------------
def test_relations_reconstruites_sont_les_egalites_gardees_du_fichier_commun(couche):
    assert regles_reconstruites() == ["rel:total_len_fwd=n_fwd*mean_fwd", "rel:total_len_bwd=n_bwd*mean_bwd",
                                      "rel:pkt_len_var=pkt_len_std^2"]
    assert set(couche.noms_dependantes) == set(DEPENDANTES)
    assert set(couche.noms_independantes) == set(INDEPENDANTES)
    contenu = json.loads(CONTRAINTES.read_text(encoding="utf-8"))["regles"]
    for nom in regles_reconstruites():                     # toutes gardées ET imposées
        r = contenu[nom]
        assert r["decision"] == "gardee" and r["imposee_modele_B"]


def test_relations_ecartees_sont_les_inegalites_et_les_non_gardees(couche):
    assert len(couche.relations_ecartees) == 0              # la couche est construite avec les égalités seulement
    toutes = CoucheReconstruction(SCALER, SCHEMA, regles_imposees())     # les 10 relations « rel » gardées
    assert sorted(toutes.noms_dependantes) == sorted(DEPENDANTES)
    assert len(toutes.relations_ecartees) == 7              # 7 relations « a <= b » : pas des égalités
    contenu = json.loads(CONTRAINTES.read_text(encoding="utf-8"))["regles"]
    rel_gardees = [n for n, r in contenu.items() if n.startswith("rel:") and r["decision"] == "gardee"]
    assert len(rel_gardees) == 10 and len(rel_gardees) == 3 + len(toutes.relations_ecartees)


def test_aucune_variable_dependante_n_est_entree_d_une_autre_relation(couche):
    assert not set(couche.noms_dependantes) & set(couche.noms_independantes)
    mauvais = {**SCHEMA, "relations": SCHEMA["relations"] + [
        {"name": "x", "kind": "sq", "cols": ["packet_length_std", "packet_length_mean"]},
        {"name": "y", "kind": "sq", "cols": ["packet_length_mean", "packet_length_variance"]}]}
    with pytest.raises(ValueError, match="ordre de calcul"):
        CoucheReconstruction(SCALER, mauvais, ["rel:x", "rel:y"])


# ----------------------------------------------------------------------------
# Égalités exactes, bornes, gradient
# ----------------------------------------------------------------------------
def test_egalites_exactes_en_sortie_aux_arrondis_pres(couche):
    y = _y()
    sortie = couche(y)
    x = couche.inverse(sortie)
    hors = couche.taux_bornes(y)
    assert max(hors.values()) < 0.5                         # il reste assez de lignes non bornées
    n_f, m_f, t_f = (COL[c] for c in ("total_fwd_packets", "fwd_packet_length_mean", "total_length_of_fwd_packets"))
    n_b, m_b, t_b = (COL[c] for c in ("total_backward_packets", "bwd_packet_length_mean", "total_length_of_bwd_packets"))
    s, v = COL["packet_length_std"], COL["packet_length_variance"]
    for (t, a, b, carre), nom in (((t_f, n_f, m_f, False), "fwd"), ((t_b, n_b, m_b, False), "bwd"),
                                  ((v, s, None, True), "var")):
        calcule = x[:, a] ** 2 if carre else x[:, a] * x[:, b]
        libre = sortie[:, t].abs() < 1.0                                   # lignes non bornées
        assert libre.sum() > 100, nom
        np.testing.assert_allclose(x[libre, t].numpy(), calcule[libre].numpy(), rtol=1e-3, atol=1e-3, err_msg=nom)


def test_aucune_violation_pour_p1_sur_les_lignes_non_bornees(couche):
    """Les trois règles d'égalité sont respectées au sens de l'outil de P1 (rtol 1e-2, atol 1) hors bornage."""
    y = _y(3000, graine=1)
    sortie = couche(y)
    x = couche.inverse(sortie).numpy().astype(np.float64)
    libre = np.ones(len(y), dtype=bool)
    for c in DEPENDANTES:
        libre &= np.abs(sortie[:, COL[c]].numpy()) < 1.0
    assert libre.sum() > 100
    viol = check_rows(pd.DataFrame(x[libre], columns=VARIABLES), SCHEMA)
    for nom in regles_reconstruites():
        assert not viol[nom].any(), nom
    # témoin : avant reconstruction, les mêmes règles sont cassées sur des sorties aléatoires
    avant = check_rows(pd.DataFrame(couche.inverse(y).numpy().astype(np.float64), columns=VARIABLES), SCHEMA)
    assert all(avant[nom].mean() > 0.5 for nom in regles_reconstruites())


def test_sortie_dans_moins_un_un_meme_pour_des_entrees_extremes(couche):
    g = torch.Generator().manual_seed(3)
    y = torch.where(torch.rand(4000, 63, generator=g) < 0.5, -1.0, 1.0)      # coins du cube
    sortie = couche(y)
    assert sortie.min() >= -1.0 and sortie.max() <= 1.0 and torch.isfinite(sortie).all()
    sortie2 = couche(_y(2000, 4, amplitude=1.0))
    assert sortie2.min() >= -1.0 and sortie2.max() <= 1.0


def test_colonnes_non_dependantes_inchangees(couche):
    y = _y(500, 5)
    sortie = couche(y)
    autres = [i for i in range(63) if VARIABLES[i] not in DEPENDANTES]
    assert torch.equal(sortie[:, autres], y[:, autres])
    assert not torch.equal(sortie[:, [COL[c] for c in DEPENDANTES]], y[:, [COL[c] for c in DEPENDANTES]])


def test_gradient_non_nul_vers_les_variables_independantes(couche):
    y = _y(256, 6, amplitude=0.4).requires_grad_(True)
    sortie = couche(y)
    for dep, entrees in (("total_length_of_fwd_packets", ("total_fwd_packets", "fwd_packet_length_mean")),
                         ("total_length_of_bwd_packets", ("total_backward_packets", "bwd_packet_length_mean")),
                         ("packet_length_variance", ("packet_length_std",))):
        y.grad = None
        sortie[:, COL[dep]].sum().backward(retain_graph=True)
        assert (y.grad[:, [COL[c] for c in entrees]].abs() > 0).any(), dep
        assert y.grad[:, COL[dep]].abs().max() == 0          # la sortie ne dépend plus de la valeur générée
    y.grad = None
    sortie.sum().backward()
    assert (y.grad[:, [COL[c] for c in INDEPENDANTES]].abs().sum(dim=0) > 0).all()


# ----------------------------------------------------------------------------
# Intégration : générateur, state_dict, config, run
# ----------------------------------------------------------------------------
def test_state_dict_identique_a_celui_d_un_generateur_de_p2():
    g = Generator(16, 11, 63, 8, [32, 32])
    cles = list(g.state_dict())
    r = avec_reconstruction(Generator(16, 11, 63, 8, [32, 32]))
    assert isinstance(r, GenerateurReconstruit) and list(r.state_dict()) == cles
    r.load_state_dict(g.state_dict())
    sortie = r(torch.randn(8, 16), torch.arange(8))
    assert sortie.shape == (8, 63) and sortie.abs().max() <= 1.0
    assert sum(p.numel() for p in r.parameters()) == sum(p.numel() for p in g.parameters())


def test_config_B_recon_active_la_couche_et_lit_lambda_plaus_depuis_la_selection():
    brut = yaml.safe_load((CONFIGS / "B_recon_c2.yaml").read_text(encoding="utf-8"))
    assert "plausibilite" not in brut and brut["reconstruction"] == {"actif": True}
    config = charger_config(CONFIGS / "B_recon_c2.yaml", surcharges={"plausibilite": {"lambda": 0.03}})
    generateur, _ = construire_modeles(config)
    assert isinstance(generateur, GenerateurReconstruit)
    sans, _ = construire_modeles(charger_config(CONFIGS / "B_c2.yaml"))
    assert not isinstance(sans, GenerateurReconstruit)


def test_run_B_recon_avec_le_runner_de_p2_egalites_et_checkpoint(mini_c2):
    parent, dossier = mini_c2
    run = lancer(_config_p3(dossier, parent, plausibilite={"lambda": 0.1}, reconstruction={"actif": True}),
                 run_root=dossier / "runs", run_name="Brecon")
    resume = json.loads((run / "run_summary.json").read_text(encoding="utf-8"))
    assert resume["status"] == "completed" and resume["counters"]["critic_updates"] == 20
    config = yaml.safe_load((run / "config_effective.yaml").read_text(encoding="utf-8"))
    generateur, _ = construire_modeles(config)
    assert isinstance(generateur, GenerateurReconstruit)
    generateur.load_state_dict(_etat(run)["generator"])        # même format de checkpoint que P2
    generateur.eval()
    with torch.no_grad():
        sortie = generateur(torch.randn(200, config["model"]["latent_dim"]), torch.arange(200) % 11)
    couche = generateur.reconstruction
    assert sortie.abs().max() <= 1.0
    x = couche.inverse(sortie)
    libre = sortie[:, COL["total_length_of_fwd_packets"]].abs() < 1.0
    if libre.any():
        np.testing.assert_allclose(x[libre, COL["total_length_of_fwd_packets"]].numpy(),
                                   (x[:, COL["total_fwd_packets"]] * x[:, COL["fwd_packet_length_mean"]])[libre].numpy(),
                                   rtol=1e-3, atol=1e-3)
    bilan = json.loads((run / "p3_validation.json").read_text(encoding="utf-8"))
    assert bilan["penalite_plausibilite"] >= 0 and bilan["empreinte_reference"] in (True, False)
    # build_models de P2 est bien restauré après le run
    import cybervision_gan.experiments.runner as r2
    assert r2.build_models.__module__ == "cybervision_gan.experiments.runner"
