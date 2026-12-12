"""Crée le zip du CODE (sans données, sans checkpoints, sans poids) à déposer sur le Drive pour Colab.

Contient : cybervision_data (sans parquets), cybervision_gan, cybervision_plausibility (sans `sorties/`).
Exclut : .venv, .git, caches, *.parquet, *.pt, *.pth, *.ckpt, *.joblib, *.zip, `sorties/`, `raw/`, `interim/`, le dossier
`data/processed/reduced`. Vérifie à la fin que les fichiers indispensables y sont et qu'AUCUNE donnée privée n'y est.

Depuis la racine de la repo :
    python cybervision_plausibility/creer_zip_colab.py [--sortie chemin.zip]
Puis déposer `cybervision-gen.zip` dans « Mon Drive / CyberVision_P3_v2 » (voir le guide d'exécution Colab).
"""
from __future__ import annotations

import argparse
import hashlib
import zipfile
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
DOSSIERS = ["cybervision_data", "cybervision_gan", "cybervision_plausibility"]
EXCLURE_DOSSIERS = {".venv", ".git", "__pycache__", ".pytest_cache", ".ipynb_checkpoints", "sorties", "raw", "interim",
                    "reduced", "checkpoints"}
EXCLURE_EXTENSIONS = {".parquet", ".pt", ".pth", ".ckpt", ".zip", ".pyc", ".joblib"}
INDISPENSABLES = [
    "cybervision-gen/cybervision_plausibility/pipeline_colab.py",
    "cybervision-gen/cybervision_plausibility/donnees_colab.py",
    "cybervision-gen/cybervision_plausibility/choix_variante.py",
    "cybervision-gen/cybervision_plausibility/complement_seed43.py",
    "cybervision-gen/cybervision_plausibility/resultats/v2/classifieur_auxiliaire/classifieur_auxiliaire.json",
    "cybervision-gen/cybervision_plausibility/resultats/v2/regime_reduit/verification_fractions.json",
    "cybervision-gen/cybervision_gan/configs/model_a_calibration_small.yaml",
    "cybervision-gen/cybervision_data/artifacts/scaler.json",
    "cybervision-gen/cybervision_data/artifacts/contraintes_harmonisees.json",
]


def a_garder(chemin: Path) -> bool:
    morceaux = set(chemin.relative_to(RACINE).parts)
    return not (morceaux & EXCLURE_DOSSIERS) and chemin.suffix not in EXCLURE_EXTENSIONS


def creer(sortie: Path) -> list[str]:
    noms = []
    with zipfile.ZipFile(sortie, "w", zipfile.ZIP_DEFLATED) as zf:
        for nom in DOSSIERS:
            for chemin in sorted((RACINE / nom).rglob("*")):
                if chemin.is_file() and a_garder(chemin):
                    arc = (Path("cybervision-gen") / chemin.relative_to(RACINE)).as_posix()
                    zf.write(chemin, arc)
                    noms.append(arc)
    manquants = [f for f in INDISPENSABLES if f not in noms]
    interdits = [n for n in noms if Path(n).suffix in EXCLURE_EXTENSIONS or "/sorties/" in n or "/reduced/" in n]
    if manquants or interdits:
        raise RuntimeError(f"zip invalide : manquants={manquants} interdits={interdits}")
    return noms


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sortie", type=Path, default=RACINE / "cybervision-gen.zip")
    args = parser.parse_args(argv)
    noms = creer(args.sortie)
    sha = hashlib.sha256(args.sortie.read_bytes()).hexdigest()
    print(f"{len(noms)} fichiers -> {args.sortie} ({args.sortie.stat().st_size / 1e6:.1f} Mo)\nSHA-256 du zip : {sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
