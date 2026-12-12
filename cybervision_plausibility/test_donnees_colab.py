"""Tests de la vérification des SHA-256 (fichiers factices) : un seul écart arrête tout."""
from __future__ import annotations

import hashlib
import json

import pytest

import donnees_colab as dc


def _sha(octets: bytes) -> str:
    return hashlib.sha256(octets).hexdigest()


@pytest.fixture
def faux(tmp_path):
    drive_d, drive_c, repo = tmp_path / "donnees", tmp_path / "classifieurs", tmp_path / "repo"
    donnees = {"val_scaled.parquet": b"val", "train_scaled.parquet": b"train", "train_raw.parquet": b"raw",
               "reduced/frac0p01/train_scaled.parquet": b"f1", "reduced/frac0p05/train_scaled.parquet": b"f5",
               "reduced/frac0p1/train_scaled.parquet": b"f10"}
    for nom, c in donnees.items():
        (drive_d / nom).parent.mkdir(parents=True, exist_ok=True)
        (drive_d / nom).write_bytes(c)
    classifieurs = {n: f"poids-{n}".encode() for n in dc.ATTENDUS_CLASSIFIEURS}
    for n, c in classifieurs.items():
        (drive_c / n).mkdir(parents=True)
        (drive_c / n / dc.NOM_POIDS).write_bytes(c)
        (drive_c / n / dc.NOM_META).write_text(json.dumps({"sha256": _sha(c)}), encoding="utf-8")
    ad = {n: _sha(c) for n, c in donnees.items()}
    ac = {n: _sha(c) for n, c in classifieurs.items()}
    return drive_d, drive_c, repo, ad, ac


def test_tout_conforme_copie_et_verifie(faux):
    drive_d, drive_c, repo, ad, ac = faux
    rapport = dc.verifier_et_installer(drive_d, drive_c, repo, attendus_donnees=ad, attendus_classifieurs=ac)
    assert all(r["ok"] for r in rapport) and len(rapport) == 6 + 3 + 4
    local = repo / "cybervision_data" / "data" / "processed"
    assert (local / "reduced" / "frac0p01" / "val_scaled.parquet").read_bytes() == b"val"      # validation copiée dans la fraction
    assert (repo / "cybervision_plausibility" / "sorties" / "classifieur_auxiliaire_frac0p1" / dc.NOM_META).is_file()
    dc.verifier_et_installer(drive_d, drive_c, repo, attendus_donnees=ad, attendus_classifieurs=ac)   # reprise : idempotent


@pytest.mark.parametrize("cible", ["val_scaled.parquet", "reduced/frac0p05/train_scaled.parquet", "train_raw.parquet"])
def test_un_seul_octet_different_arrete(faux, cible):
    drive_d, drive_c, repo, ad, ac = faux
    (drive_d / cible).write_bytes(b"corrompu")
    with pytest.raises(dc.ErreurDonnees, match="ARRÊT"):
        dc.verifier_et_installer(drive_d, drive_c, repo, attendus_donnees=ad, attendus_classifieurs=ac)


def test_classifieur_different_ou_absent_arrete(faux):
    drive_d, drive_c, repo, ad, ac = faux
    (drive_c / "classifieur_auxiliaire_frac0p01" / dc.NOM_POIDS).write_bytes(b"autre")
    with pytest.raises(dc.ErreurDonnees, match="frac0p01"):
        dc.verifier_et_installer(drive_d, drive_c, repo, attendus_donnees=ad, attendus_classifieurs=ac)
    (drive_c / "classifieur_auxiliaire_frac0p01" / dc.NOM_POIDS).unlink()
    with pytest.raises(dc.ErreurDonnees, match="absent"):
        dc.verifier_et_installer(drive_d, drive_c, repo, attendus_donnees=ad, attendus_classifieurs=ac)


def test_json_du_classifieur_incoherent_arrete(faux):
    drive_d, drive_c, repo, ad, ac = faux
    (drive_c / "classifieur_auxiliaire" / dc.NOM_META).write_text(json.dumps({"sha256": "0" * 64}), encoding="utf-8")
    with pytest.raises(dc.ErreurDonnees, match="JSON"):
        dc.verifier_et_installer(drive_d, drive_c, repo, attendus_donnees=ad, attendus_classifieurs=ac)


def test_constantes_conformes_aux_valeurs_annoncees():
    assert dc.ATTENDUS_DONNEES["val_scaled.parquet"].startswith("f854703b")
    assert dc.ATTENDUS_DONNEES["train_scaled.parquet"].startswith("e2973daf")
    assert {k: v[:8] for k, v in dc.ATTENDUS_CLASSIFIEURS.items()} == {
        "classifieur_auxiliaire": "0d172723", "classifieur_auxiliaire_frac0p01": "3b7fdb3f",
        "classifieur_auxiliaire_frac0p05": "22f0d8a2", "classifieur_auxiliaire_frac0p1": "f9588c92"}


def test_constantes_identiques_aux_fichiers_versionnes():
    """Les valeurs codées = celles des JSON versionnés (journal / vérification des fractions)."""
    res = dc.DOSSIER / "resultats" / "v2"
    ver = json.loads((res / "regime_reduit" / "verification_fractions.json").read_text(encoding="utf-8"))
    for f in dc.FRACTIONS:
        assert dc.ATTENDUS_DONNEES[f"reduced/{f}/train_scaled.parquet"] == ver[f]["sha256_train_scaled_reduit"]
        assert ver[f]["sha256_val_scaled_copie"] == dc.ATTENDUS_DONNEES["val_scaled.parquet"]
    plein = json.loads((res / "classifieur_auxiliaire" / "classifieur_auxiliaire.json").read_text(encoding="utf-8"))
    assert plein["sha256"] == dc.ATTENDUS_CLASSIFIEURS["classifieur_auxiliaire"]
    assert plein["train_sha256"] == dc.ATTENDUS_DONNEES["train_scaled.parquet"]
    assert plein["val_sha256"] == dc.ATTENDUS_DONNEES["val_scaled.parquet"]
    for f in dc.FRACTIONS:
        meta = json.loads((res / "regime_reduit" / f"classifieur_{f}.json").read_text(encoding="utf-8"))
        assert meta["sha256"] == dc.ATTENDUS_CLASSIFIEURS[f"classifieur_auxiliaire_{f}"]
