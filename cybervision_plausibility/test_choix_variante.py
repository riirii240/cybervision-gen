"""Tests de la règle de choix de la variante retenue (données écrites à la main)."""
from __future__ import annotations

import json

import pandas as pd
import pytest

import choix_variante as chv


def _m(distance=0.10, penalite=1.0, diversite=0.9, copies=0.0, fidelite=0.5):
    return {"distance": distance, "penalite": penalite, "diversite": diversite, "copies": copies, "fidelite": fidelite}


def _base(**variantes):
    mesures = {"A": _m(penalite=2.0, fidelite=0.3), "B": _m(fidelite=0.4)}
    mesures.update(variantes)
    return mesures


def test_meilleure_fidelite_parmi_les_admissibles():
    r = chv.choisir(_base(C_aux=_m(fidelite=0.7), C_proj=_m(fidelite=0.6)))
    assert r["variante"] == "C_aux" and "admissible" in r["raison"]


@pytest.mark.parametrize("cas, x", [
    ("distance", _m(distance=0.1101, fidelite=0.99)),          # > 1,10 × 0,10
    ("penalite", _m(penalite=1.101, fidelite=0.99)),           # > 1,10 × pénalité(B) = 1,1
    ("diversite", _m(diversite=0.80999, fidelite=0.99)),       # < 0,90 × 0,9
    ("copies", _m(copies=1e-6, fidelite=0.99)),                # A à 0 copie : toute augmentation exclut
])
def test_chaque_condition_exclut(cas, x):
    r = chv.choisir(_base(C_aux=x))
    ligne = next(l for l in r["tableau"] if l["variante"] == "C_aux")
    assert ligne[f"{cas}_ok"] is False and not ligne["admissible"]
    assert r["variante"] == "B"


def test_bornes_incluses():
    x = _m(distance=0.11, penalite=1.1, diversite=0.81, copies=0.0, fidelite=0.99)
    mesures = _base(C_aux=x)
    mesures["A"]["distance"] = 0.1
    r = chv.choisir(mesures)
    ligne = next(l for l in r["tableau"] if l["variante"] == "C_aux")
    assert ligne["distance_ok"] and ligne["penalite_ok"] and ligne["diversite_ok"] and ligne["copies_ok"]


def test_egalite_la_plus_simple_et_ordre():
    r = chv.choisir(_base(C_aux=_m(fidelite=0.4), C_proj=_m(fidelite=0.4), B_recon=_m(fidelite=0.4)))
    assert r["variante"] == "B"                                          # B, B_recon, C_aux, C_proj : B d'abord
    mesures = _base(C_aux=_m(fidelite=0.5), C_proj=_m(fidelite=0.5), B_recon=_m(fidelite=0.5))
    assert chv.choisir(mesures)["variante"] == "B_recon"                 # B_recon avant C_aux
    mesures = _base(C_proj_aux=_m(fidelite=0.5), C_proj=_m(fidelite=0.5))
    assert chv.choisir(mesures)["variante"] == "C_proj"
    assert chv.ORDRE == ("B", "B_recon", "C_aux", "C_proj", "C_proj_aux")


def test_egalite_a_1e12_pres():
    r = chv.choisir(_base(C_aux=_m(fidelite=0.4 + 1e-14)))
    assert r["variante"] == "B"


def test_aucune_admissible_donne_B_documente():
    mesures = _base(C_aux=_m(distance=1.0), C_proj=_m(copies=0.1))
    mesures["B"] = _m(diversite=0.1)                                     # B lui-même non admissible (diversité)
    r = chv.choisir(mesures)
    assert r["variante"] == "B" and "aucune variante admissible" in r["raison"]


def test_A_jamais_candidate_et_B_absent_arrete():
    r = chv.choisir(_base(C_aux=_m(fidelite=0.9)))
    assert "A" not in {l["variante"] for l in r["tableau"]}
    with pytest.raises(ValueError, match="B absent"):
        chv.choisir({"A": _m(), "C_aux": _m()})
    with pytest.raises(ValueError, match="A-C2"):
        chv.choisir({"B": _m()})


def test_lecture_des_csv_et_ecriture_du_json(tmp_path):
    lignes = []
    for modele, div, cop, fid in (("A", 0.9, 0.0, 0.3), ("B", 0.9, 0.0, 0.4), ("C_aux", 0.85, 0.0, 0.8)):
        for classe in ("Bot", chv.MOYENNE_RARES):
            lignes += [{"modele": modele, "seed": 42, "classe": classe, "metrique": "diversite_apres", "valeur": div},
                       {"modele": modele, "seed": 42, "classe": classe, "metrique": "quasi_copies_apres", "valeur": cop},
                       {"modele": modele, "seed": 42, "classe": classe, "metrique": "fidelite_rf_apres", "valeur": fid}]
    lignes.append({"modele": "C_aux", "seed": 43, "classe": chv.MOYENNE_RARES, "metrique": "fidelite_rf_apres", "valeur": 0.0})
    pd.DataFrame(lignes).to_csv(tmp_path / "metriques_par_seed.csv", index=False)
    pd.DataFrame([{"modele": m, "seed": 42, "distance_validation": 0.1, "penalite_validation": 2.0 if m == "A" else 1.0}
                  for m in ("A", "B", "C_aux")]).to_csv(tmp_path / "instrumentation_runs.csv", index=False)
    sortie = tmp_path / "res" / "variante_retenue.json"
    r = chv.choisir_depuis_dossier(tmp_path, sortie)
    ecrit = json.loads(sortie.read_text(encoding="utf-8"))
    assert r["variante"] == ecrit["variante"] == "C_aux" and ecrit["seed"] == 42
    assert (tmp_path / "res" / "choix_variante.md").is_file() and (tmp_path / "res" / "choix_variante_tableau.csv").is_file()
    import regime_reduit as rr                                             # le fichier écrit est lisible par la tâche 9/10
    assert rr.lire_variante_retenue(sortie) == "C_aux"


def test_mesure_manquante_leve_une_erreur(tmp_path):
    m = pd.DataFrame([{"modele": "A", "seed": 42, "classe": chv.MOYENNE_RARES, "metrique": "diversite_apres", "valeur": 1.0}])
    i = pd.DataFrame([{"modele": "A", "seed": 42, "distance_validation": 0.1, "penalite_validation": 1.0}])
    with pytest.raises(ValueError, match="mesures absentes"):
        chv.mesures_depuis_csv(m, i)
