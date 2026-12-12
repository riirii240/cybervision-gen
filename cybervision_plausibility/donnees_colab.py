"""Installation et vérification des données et des classifieurs auxiliaires pour le pipeline Colab.

AUCUN run ne démarre si un seul SHA-256 diffère (`ErreurDonnees`). Fichiers vérifiés (octets) :
  * val_scaled.parquet (f854703b…), train_scaled.parquet (e2973daf…) : données P1 de la décision du 12/12 ;
  * train_raw.parquet : SHA-256 calculé en local le 12/12 (P1 n'en publie pas ; sert de contrôle de copie) ;
  * train_scaled des fractions 1 / 5 / 10 % (valeurs de `verification_fractions.json`, SHA-256 des listes d'identifiants
    de P1 déjà comparés au MANIFEST) ; la validation copiée dans chaque dossier de fraction doit valoir celle de val_scaled ;
  * les 4 classifieurs auxiliaires gelés (poids) : plein train + 3 fractions, contre le SHA-256 écrit dans leur JSON ET
    contre la valeur codée ici.
Disposition attendue sur le Drive (voir le guide d'exécution Colab) :
    donnees/{train_scaled,train_raw,val_scaled}.parquet, donnees/reduced/frac{0p01,0p05,0p1}/train_scaled.parquet
    classifieurs/{classifieur_auxiliaire,classifieur_auxiliaire_frac0p01,..._frac0p05,..._frac0p1}/classifieur_auxiliaire.{pt,json}
Les fichiers sont copiés sur le disque local de Colab (rapide), puis le SHA-256 est calculé sur la COPIE utilisée par les runs.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any

DOSSIER = Path(__file__).resolve().parent
RACINE = DOSSIER.parent

ATTENDUS_DONNEES = {
    "val_scaled.parquet": "f854703b4e391da6f753c044f5c1dfe7ad1bcc55b2c8a63f8e4097d86cf9755d",
    "train_scaled.parquet": "e2973dafd3f2fc993bb1e67a708fdfe4d1ba29c746cd51fa78e5ee6c17f77f2f",
    "train_raw.parquet": "321755fe219a7d5e25c31dcb8a6c9cd7db0190e0dec103e8e5156537cd1f24d1",     # calculé en local (12/12)
    "reduced/frac0p01/train_scaled.parquet": "c6d676b8b095dd674ec1abfb9068f625b2b055c3fa0116ce003f734e57cb5d53",
    "reduced/frac0p05/train_scaled.parquet": "ea4eac1ff4681456b066c95f34f31e08dfe908f8f9baa53e174682901c6fa865",
    "reduced/frac0p1/train_scaled.parquet": "1186ea7a0409ae9f3578d1608e02275d086d2e803d71526464edee1537fc83ce",
}
ATTENDUS_CLASSIFIEURS = {
    "classifieur_auxiliaire": "0d1727236be299f1cb15403116cb2673bdcebbd6f5a21554de85045c18e41081",
    "classifieur_auxiliaire_frac0p01": "3b7fdb3f31ebc18e4adb941f60f422f7ab843085aab713c662d4c264654d0c69",
    "classifieur_auxiliaire_frac0p05": "22f0d8a26c3ff9ef569514c8c207560bed86f592ef703ac8e8a26d0881ed7180",
    "classifieur_auxiliaire_frac0p1": "f9588c9239dc980a435d51fb21a9c00b0e102dc31dab51919262ffd3fe82504a",
}
FRACTIONS = ("frac0p01", "frac0p05", "frac0p1")
NOM_POIDS, NOM_META = "classifieur_auxiliaire.pt", "classifieur_auxiliaire.json"


class ErreurDonnees(RuntimeError):
    """Un fichier manque ou son SHA-256 diffère : arrêt avant tout run."""


def sha256_fichier(chemin: Path) -> str:
    h = hashlib.sha256()
    with open(chemin, "rb") as f:
        for bloc in iter(lambda: f.read(1 << 22), b""):
            h.update(bloc)
    return h.hexdigest()


def _installer(source: Path, destination: Path, attendu: str, rapport: list[dict[str, Any]], etiquette: str) -> None:
    """Copie `source` → `destination` si besoin, puis vérifie le SHA-256 de la copie utilisée."""
    if not source.is_file() and not destination.is_file():
        raise ErreurDonnees(f"{etiquette} : fichier absent (Drive : {source}).")
    copie = True
    if destination.is_file():                                       # reprise : copie locale déjà correcte → pas de recopie
        copie = sha256_fichier(destination) != attendu
    if copie:
        if not source.is_file():
            raise ErreurDonnees(f"{etiquette} : copie locale incorrecte et source absente ({source}).")
        destination.parent.mkdir(parents=True, exist_ok=True)
        if source.resolve() != destination.resolve():
            shutil.copyfile(source, destination)
    sha = sha256_fichier(destination)
    ok = sha == attendu
    rapport.append({"fichier": etiquette, "sha256": sha, "attendu": attendu, "ok": ok})
    if not ok:
        raise ErreurDonnees(f"{etiquette} : SHA-256 {sha[:12]}… ≠ attendu {attendu[:12]}… — ARRÊT, aucun run lancé.")


def verifier_et_installer(drive_donnees: Path, drive_classifieurs: Path, repo: Path, *,
                          attendus_donnees: dict[str, str] | None = None,
                          attendus_classifieurs: dict[str, str] | None = None) -> list[dict[str, Any]]:
    """Copie les données et classifieurs du Drive dans le dépôt local et vérifie TOUS les SHA-256 (arrêt au premier écart)."""
    attendus_donnees = attendus_donnees or ATTENDUS_DONNEES
    attendus_classifieurs = attendus_classifieurs or ATTENDUS_CLASSIFIEURS
    drive_donnees, drive_classifieurs, repo = Path(drive_donnees), Path(drive_classifieurs), Path(repo)
    local = repo / "cybervision_data" / "data" / "processed"
    sorties = repo / "cybervision_plausibility" / "sorties"
    rapport: list[dict[str, Any]] = []
    for nom, attendu in attendus_donnees.items():
        _installer(drive_donnees / nom, local / nom, attendu, rapport, f"données/{nom}")
    val = attendus_donnees["val_scaled.parquet"]
    for f in FRACTIONS:                                              # le runner lit val_scaled.parquet dans le dossier de la fraction
        if f"reduced/{f}/train_scaled.parquet" in attendus_donnees:
            _installer(local / "val_scaled.parquet", local / "reduced" / f / "val_scaled.parquet", val, rapport,
                       f"données/reduced/{f}/val_scaled.parquet (copie de la validation)")
    for nom, attendu in attendus_classifieurs.items():
        _installer(drive_classifieurs / nom / NOM_POIDS, sorties / nom / NOM_POIDS, attendu, rapport, f"classifieurs/{nom}/{NOM_POIDS}")
        meta_src, meta_dst = drive_classifieurs / nom / NOM_META, sorties / nom / NOM_META
        if meta_src.is_file() and meta_src.resolve() != meta_dst.resolve():
            meta_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(meta_src, meta_dst)
        if not meta_dst.is_file():
            raise ErreurDonnees(f"classifieurs/{nom} : {NOM_META} absent.")
        sha_json = json.loads(meta_dst.read_text(encoding="utf-8")).get("sha256")
        if sha_json != attendu:
            raise ErreurDonnees(f"classifieurs/{nom} : le JSON annonce {str(sha_json)[:12]}… ≠ attendu {attendu[:12]}…")
    return rapport


def main(argv: list[str] | None = None) -> int:
    import argparse
    p = argparse.ArgumentParser(description="Vérifie les SHA-256 des données et des classifieurs (copie dans le dépôt local).")
    p.add_argument("--drive-donnees", type=Path, required=True)
    p.add_argument("--drive-classifieurs", type=Path, required=True)
    p.add_argument("--repo", type=Path, default=RACINE)
    a = p.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    for ligne in verifier_et_installer(a.drive_donnees, a.drive_classifieurs, a.repo):
        print(("OK  " if ligne["ok"] else "ÉCART ") + f"{ligne['sha256'][:12]}…  {ligne['fichier']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
