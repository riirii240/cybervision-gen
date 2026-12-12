"""Tests de la préparation des tâches 9 et 10 (CPU, données artificielles) + vérification « un seul facteur » de B_recon."""
from __future__ import annotations

import gzip
import json

import numpy as np
import pandas as pd
import pytest
import yaml

import calibration_cls as cc
import regime_reduit as rr
import variantes as va
from entrainement import CONFIGS, EMPREINTE_REFERENCE, charger_config
from test_calibration_cls import _choix_plaus, _meta
from test_variantes import _choix_cls


# ---------------------------------------------------------------- B_recon : λ_plaus de la tâche 3, un seul facteur
def test_B_recon_lit_lambda_plaus_de_la_tache_3_et_ne_change_que_la_reconstruction(tmp_path):
    assert "lambda" not in (yaml.safe_load((CONFIGS / "B_recon_c2.yaml").read_text(encoding="utf-8")).get("plausibilite") or {})
    for lam in (0.03, 0.1, 0.3):
        kw = dict(choix_plaus=_choix_plaus(tmp_path, lam), choix_cls=_choix_cls(tmp_path), meta_classifieur=_meta(tmp_path))
        recon = va.config_variante("B_recon", **kw)
        b = charger_config(CONFIGS / "B_c2.yaml", lambda_plaus=lam)               # B retenu au même λ
        assert recon["plausibilite"]["lambda"] == lam
        assert {k for k in set(recon) | set(b) if recon.get(k) != b.get(k)} == {"project", "reconstruction", "p3"}
        assert (recon["project"]["seed"], recon["reconstruction"]) == (b["project"]["seed"], {"actif": True})
        assert recon["project"]["name"] != b["project"]["name"] and not (recon.get("classification_auxiliaire") or {}).get("lambda")


# ---------------------------------------------------------------- fractions
def _donnees(tmp_path):
    d = tmp_path / "processed"
    (d / "splits" / "reduced").mkdir(parents=True)
    rng = np.random.default_rng(0)
    cols = {f"v{i}": rng.normal(size=300).astype(np.float32) for i in range(3)}
    train = pd.DataFrame({"row_uid": np.arange(300), **cols, "label": np.where(np.arange(300) < 250, "BENIGN", "Bot")})
    val = pd.DataFrame({"row_uid": np.arange(1000, 1050), **{k: v[:50] for k, v in cols.items()}, "label": "Bot"})
    train.to_parquet(d / "train_scaled.parquet"); val.to_parquet(d / "val_scaled.parquet")
    manifest = {"files_sha256": {}}
    for f, n in ((0.01, 20), (0.05, 60), (0.1, 120)):
        ids = np.arange(n)
        pd.DataFrame({"row_uid": ids}).to_csv(d / "splits" / "reduced" / f"train_frac{f}_ids.csv.gz", index=False)
        manifest["files_sha256"][f"splits/reduced/train_frac{f}_ids.csv.gz"] = rr.sha256_ids(ids)
    (d / "MANIFEST.json").write_text(json.dumps(manifest), encoding="utf-8")
    return d


def test_preparer_verifie_et_ecrit_les_fractions(tmp_path):
    d = _donnees(tmp_path)
    r = rr.preparer(donnees=d)
    assert r["emboitement_ok"] and r["split_test_lu"] is False
    for nom, n in (("frac0p01", 20), ("frac0p05", 60), ("frac0p1", 120)):
        assert r[nom]["n"] == n and r[nom]["sha256_ids_conforme_manifest"] and r[nom]["dans_validation"] == 0
        assert len(pd.read_parquet(d / "reduced" / nom / "train_scaled.parquet")) == n
        assert (d / "reduced" / nom / "val_scaled.parquet").is_file()
    assert not any("test" in p.name for p in d.rglob("*") if p.is_file())          # aucun fichier test ouvert/créé


def test_preparer_refuse_sha_faux_fuite_validation_ou_emboitement(tmp_path):
    d = _donnees(tmp_path)
    manifest = json.loads((d / "MANIFEST.json").read_text()); cle = "splits/reduced/train_frac0.05_ids.csv.gz"
    manifest["files_sha256"][cle] = "0" * 64
    (d / "MANIFEST.json").write_text(json.dumps(manifest))
    with pytest.raises(RuntimeError, match="frac0p05"):
        rr.preparer(donnees=d, ecrire_parquets=False)
    d2 = _donnees(tmp_path / "b")
    pd.DataFrame({"row_uid": [0, 1, 2, 1000]}).to_csv(d2 / "splits" / "reduced" / "train_frac0.01_ids.csv.gz", index=False)
    with pytest.raises(RuntimeError):
        rr.preparer(donnees=d2, ecrire_parquets=False)


# ---------------------------------------------------------------- configs
def _kw(tmp_path, lam_plaus=0.1, lam_cls=0.5):
    return dict(choix_plaus=_choix_plaus(tmp_path, lam_plaus), choix_cls=_choix_cls(tmp_path, lam_cls),
                meta_classifieur=_meta(tmp_path))


def _faux_classifieur(tmp_path, sha="cd" * 32):
    dossier = tmp_path / "clf"; dossier.mkdir()
    (dossier / "classifieur_auxiliaire.json").write_text(json.dumps({"sha256": sha}), encoding="utf-8")
    return dossier


def test_variante_retenue_lue_dans_un_fichier(tmp_path):
    with pytest.raises(FileNotFoundError, match="variante retenue"):
        rr.lire_variante_retenue(tmp_path / "absent.json")
    f = tmp_path / "v.json"; f.write_text(json.dumps({"variante": "A"}))
    with pytest.raises(ValueError, match="A est toujours"):
        rr.lire_variante_retenue(f)
    f.write_text(json.dumps({"variante": "C_aux"}))
    assert rr.lire_variante_retenue(f) == "C_aux"


def test_taches_9_et_10(tmp_path):
    t = rr.taches("C_aux")
    assert t["9"] == [{"modele": "A", "seed": 43, "fraction": None}, {"modele": "C_aux", "seed": 43, "fraction": None}]
    assert len(t["10"]) == 6 and {r["fraction"] for r in t["10"]} == {0.01, 0.05, 0.1} and {r["seed"] for r in t["10"]} == {42}


def test_tache_9_ajoute_toujours_C_aux_sauf_si_lambda_cls_nul(tmp_path):
    choix = _choix_cls(tmp_path)                                              # λ_cls retenu > 0
    t = rr.taches("C_proj", choix_cls=choix)["9"]
    assert [r["modele"] for r in t] == ["A", "C_proj", "C_aux"] and {r["seed"] for r in t} == {43}
    assert [r["modele"] for r in rr.taches("C_aux", choix_cls=choix)["9"]] == ["A", "C_aux"]       # pas de doublon
    nul = tmp_path / "nul.json"; nul.write_text(json.dumps({"lambda_cls_retenu": 0.0}))
    assert [r["modele"] for r in rr.taches("B", choix_cls=nul)["9"]] == ["A", "B"]                 # C_aux = B : sans objet
    assert [r["modele"] for r in rr.taches("B", choix_cls=choix)["10"]] == ["A", "B"] * 3          # régime réduit : 2 modèles


@pytest.mark.parametrize("modele", ["A", "B", "C_aux", "C_proj", "C_proj_aux", "B_recon"])
def test_config_pleine_donnee_seed_43_identique_a_la_seed_42_sauf_la_seed(tmp_path, modele):
    kw = _kw(tmp_path)
    c42, c43 = (rr.config_effective(modele, seed=s, **kw) for s in (42, 43))
    assert c43["project"]["seed"] == 43 and c42["project"]["seed"] == 42
    c42["project"].pop("seed"); c43["project"].pop("seed")
    assert c42 == c43
    for section in ("training", "validation"):
        assert c43[section] == yaml.safe_load(cc.cl.C2.read_text(encoding="utf-8"))[section]


@pytest.mark.parametrize("modele", ["A", "B", "C_aux", "C_proj_aux", "B_recon"])
def test_config_reduite_memes_regles_et_classifieur_sur_la_meme_fraction(tmp_path, modele):
    kw = _kw(tmp_path)
    clf = _faux_classifieur(tmp_path)
    plein = rr.config_effective(modele, seed=42, **kw)
    red = rr.config_effective(modele, seed=42, fraction=0.05, dossier_clf=clf, **kw)
    assert red["paths"]["processed_dir"].endswith("reduced/frac0p05") and plein["paths"]["processed_dir"] != red["paths"]["processed_dir"]
    for cle in ("training", "validation", "model", "plausibilite", "reconstruction"):     # mêmes règles, budget, validation
        assert red.get(cle) == plein.get(cle), cle
    if modele in ("C_aux", "C_proj_aux"):
        aux = red["classification_auxiliaire"]
        assert aux["sha256"] == "cd" * 32 and aux["sha256"] != plein["classification_auxiliaire"]["sha256"]
        assert aux["lambda"] == plein["classification_auxiliaire"]["lambda"] == 0.5 and aux["dossier"] == str(clf)
    else:
        assert not (red.get("classification_auxiliaire") or {}).get("lambda")
    assert rr.nom_run(modele, 42, 0.05, kw["choix_plaus"], kw["choix_cls"]).endswith("_frac0p05_seed42")
    assert "frac" not in rr.nom_run(modele, 43, None, kw["choix_plaus"], kw["choix_cls"])


def test_B_et_C_aux_sans_objet_si_lambda_nul(tmp_path):
    with pytest.raises(ValueError, match="B = A"):
        rr.config_modele("B", seed=42, **_kw(tmp_path, lam_plaus=0.0))
    with pytest.raises(ValueError, match="C_aux = B"):
        rr.config_modele("C_aux", seed=42, **_kw(tmp_path, lam_cls=0.0))


def test_surcharge_ne_peut_changer_que_processed_dir():
    charger_config(CONFIGS / "B_c2.yaml", surcharges={"paths": {"processed_dir": "x"}})
    with pytest.raises(ValueError):
        charger_config(CONFIGS / "B_c2.yaml", surcharges={"paths": {"artifacts_dir": "x"}})
    with pytest.raises(ValueError):
        charger_config(CONFIGS / "B_c2.yaml", surcharges={"training": {"critic_updates_budget": 1}})


# ---------------------------------------------------------------- λ = 0 : le pipeline ne s'arrête jamais sur un résultat scientifique
def test_lambda_plaus_zero_les_variantes_restantes_ont_une_config(tmp_path):
    """λ_plaus = 0 (B = A) : C_aux = A + aux, C_proj, C_proj + aux, B_recon = A + reconstruction ; seul B est sans objet."""
    kw = _kw(tmp_path, lam_plaus=0.0, lam_cls=0.5)
    for modele in ("C_aux", "C_proj", "C_proj_aux", "B_recon"):
        for fraction in (None, 0.01):
            if fraction and modele in ("C_aux", "C_proj_aux"):
                continue                                           # classifieur de la fraction : testé dans test_config_reduite
            c = rr.config_effective(modele, seed=42, fraction=fraction, **kw)
            assert c["plausibilite"]["lambda"] == 0.0
    assert rr.config_effective("C_aux", seed=42, **kw)["classification_auxiliaire"]["lambda"] == 0.5
    assert rr.config_effective("B_recon", seed=42, **kw)["reconstruction"] == {"actif": True}
    t = rr.taches("C_aux", choix_cls=kw["choix_cls"])
    assert [r["modele"] for r in t["9"]] == ["A", "C_aux"] and [r["modele"] for r in t["10"]] == ["A", "C_aux"] * 3


def test_lambda_cls_zero_les_variantes_restantes_ont_une_config(tmp_path):
    kw = _kw(tmp_path, lam_plaus=0.1, lam_cls=0.0)
    for modele in ("B", "C_proj", "B_recon"):
        assert rr.config_effective(modele, seed=42, **kw)["plausibilite"]["lambda"] == 0.1
    assert [r["modele"] for r in rr.taches("B_recon", choix_cls=kw["choix_cls"])["9"]] == ["A", "B_recon"]   # pas de C_aux


def test_deux_lambda_a_zero_reste_B_recon_et_C_proj(tmp_path):
    kw = _kw(tmp_path, lam_plaus=0.0, lam_cls=0.0)
    for modele in ("C_proj", "B_recon"):
        c = rr.config_effective(modele, seed=42, **kw)
        assert c["plausibilite"]["lambda"] == 0.0 and not (c.get("classification_auxiliaire") or {}).get("lambda")
    assert [r["modele"] for r in rr.taches("B_recon", choix_cls=kw["choix_cls"])["10"]] == ["A", "B_recon"] * 3
