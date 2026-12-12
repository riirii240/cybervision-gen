"""Empreintes d'un parquet `*_scaled` de P1, pour comparer deux copies des données.

Pourquoi : l'empreinte du protocole de validation (validation.py de P2) dépend des valeurs ET de
l'ordre des lignes de `val_scaled.parquet`. Ce script sépare les deux :
  - `fichier`                : SHA-256 des octets du fichier (change aussi avec la compression) ;
  - `ordre_row_uid`          : SHA-256 de la suite des `row_uid` dans l'ordre du fichier ;
  - `contenu_valeurs_...`    : SHA-256 des 63 variables (float32) triées par `row_uid`
                               (indépendant de l'ordre des lignes) ;
  - `contenu_labels_...`     : SHA-256 des labels triés par `row_uid`.
Deux copies ayant le même `contenu_*` mais un `ordre_row_uid` différent ne diffèrent que par l'ordre.

Lecture seule : aucun fichier n'est modifié. Dépendances : numpy, pandas (+ pyarrow).

Exemples :
    python cybervision_plausibility/outils/empreinte_donnees.py cybervision_data/data/processed/val_scaled.parquet
    # Kaggle (P2) : préciser le layout des 63 variables
    python empreinte_donnees.py "/kaggle/input/.../val_scaled (1).parquet" "/kaggle/input/.../train_scaled (1).parquet" \
        --layout /kaggle/working/cybervision_workspace_v4/cybervision_data/artifacts/matrix_layout.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

LAYOUT_DEFAUT = Path(__file__).resolve().parents[2] / "cybervision_data" / "artifacts" / "matrix_layout.json"


def _sha256(octets: bytes) -> str:
    return hashlib.sha256(octets).hexdigest()


def _sha256_fichier(chemin: Path) -> str:
    h = hashlib.sha256()
    with open(chemin, "rb") as f:
        for bloc in iter(lambda: f.read(1 << 20), b""):
            h.update(bloc)
    return h.hexdigest()


def empreintes(chemin: str | Path, variables: list[str]) -> dict:
    """Empreintes du fichier, de l'ordre des lignes et du contenu (indépendant de l'ordre)."""
    chemin = Path(chemin)
    df = pd.read_parquet(chemin, columns=["row_uid", "label"] + variables)
    uid = df["row_uid"].to_numpy(np.int64)
    trie = df.sort_values("row_uid", kind="mergesort")
    return {
        "fichier_nom": chemin.name,
        "fichier": _sha256_fichier(chemin),
        "taille_octets": chemin.stat().st_size,
        "lignes": int(len(df)),
        "row_uid_uniques": bool(pd.Index(uid).is_unique),
        "ordre_row_uid": _sha256(uid.tobytes()),
        "contenu_valeurs_triees_par_row_uid": _sha256(
            np.ascontiguousarray(trie[variables].to_numpy(np.float32)).tobytes()),
        "contenu_labels_tries_par_row_uid": _sha256("\n".join(trie["label"].astype(str)).encode("utf-8")),
        "effectifs_par_label": {str(k): int(v) for k, v in df["label"].value_counts().sort_index().items()},
        "premiers_row_uid": uid[:5].tolist(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Empreintes de parquet *_scaled (lecture seule).")
    parser.add_argument("fichiers", nargs="+", type=Path)
    parser.add_argument("--layout", type=Path, default=LAYOUT_DEFAUT,
                        help="matrix_layout.json de P1 (ordre des 63 variables)")
    parser.add_argument("--sortie", type=Path, help="écrit aussi le résultat dans ce fichier JSON")
    args = parser.parse_args(argv)
    variables = json.loads(args.layout.read_text(encoding="utf-8"))["features"]
    resultat = {"layout": _sha256(json.dumps(variables).encode("utf-8")),
                "fichiers": [empreintes(f, variables) for f in args.fichiers]}
    texte = json.dumps(resultat, indent=1, ensure_ascii=False)
    print(texte)
    if args.sortie:
        args.sortie.write_text(texte, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
