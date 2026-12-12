"""Racines des SORTIES de la v2 (runs et résultats), redirigeables vers le Drive (Colab).

Par défaut : `sorties/runs/v2` et `resultats/v2` dans le dépôt (comportement local inchangé). Sur Colab, le notebook pose
`P3_RUNS_V2` et `P3_RESULTATS_V2` AVANT d'importer les modules : checkpoints, journaux et tableaux sont alors écrits
directement sur le Drive. Les ENTRÉES versionnées (métadonnées du classifieur gelé, vérification des fractions) ne sont
jamais redirigées.
"""
from __future__ import annotations

import os
from pathlib import Path

DOSSIER = Path(__file__).resolve().parent
RUNS_V2 = Path(os.environ.get("P3_RUNS_V2") or DOSSIER / "sorties" / "runs" / "v2")
RESULTATS_V2 = Path(os.environ.get("P3_RESULTATS_V2") or DOSSIER / "resultats" / "v2")
