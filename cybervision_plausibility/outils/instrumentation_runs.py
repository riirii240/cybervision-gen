"""Instrumentation et courbes de TOUS les runs d'un dossier (lecture seule des runs ; rien n'est recalculé).

Pour chaque run : temps, mémoire GPU (pic alloué / réservé), paramètres G et critique, appareil, budget, λ, empreinte de
validation (lue dans `run_summary.json` / `p3_validation.json`), et courbes (`checkpoints/training_metrics.json` : pertes
toutes les 100 mises à jour ; figures copiées). Écrit `instrumentation_tous_les_runs.{csv,md}`, `courbes/pertes_par_run.csv`
et `courbes/<run>_*.png` dans `resultats/v2`. Les champs absents sont signalés (colonne `manquants`), jamais inventés.

    python cybervision_plausibility/outils/instrumentation_runs.py --runs cybervision_plausibility/sorties/runs/v2
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import pandas as pd

DOSSIER = Path(__file__).resolve().parents[1]
if str(DOSSIER) not in sys.path:
    sys.path.insert(0, str(DOSSIER))

import chemins  # noqa: E402
import comparaison_finale as cf  # noqa: E402
from entrainement import EMPREINTE_P2  # noqa: E402

CHAMPS = ("temps_s", "memoire_gpu_pic_alloue_mio", "parametres_generateur", "parametres_critique", "appareil")


def ligne_run(run_dir: Path) -> dict[str, Any]:
    run_dir = Path(run_dir)
    info = cf.lire_instrumentation(run_dir, empreinte=EMPREINTE_P2)       # lève si empreinte ≠ P2 ou run non terminé
    courbes = run_dir / "checkpoints" / "training_metrics.json"
    manquants = [c for c in CHAMPS if info.get(c) in (None, "")]
    if not courbes.is_file():
        manquants.append("courbes_json")
    if not (run_dir / "figures" / "training_curves.png").is_file():
        manquants.append("courbes_png")
    return {"run": run_dir.name, **info, "points_de_courbe": len(json.loads(courbes.read_text(encoding="utf-8")))
            if courbes.is_file() else 0, "manquants": ",".join(manquants)}


def ecrire(run_root: Path, sortie: Path | None = None) -> pd.DataFrame:
    run_root = Path(run_root)
    sortie = Path(sortie or chemins.RESULTATS_V2)
    (sortie / "courbes").mkdir(parents=True, exist_ok=True)
    lignes, pertes = [], []
    for run_dir in sorted(d for d in run_root.glob("*") if (d / "p3_validation.json").is_file()):
        lignes.append(ligne_run(run_dir))
        courbes = run_dir / "checkpoints" / "training_metrics.json"
        if courbes.is_file():
            pertes += [{"run": run_dir.name, **p} for p in json.loads(courbes.read_text(encoding="utf-8"))]
        for png in (run_dir / "figures").glob("*.png"):
            shutil.copy(png, sortie / "courbes" / f"{run_dir.name}__{png.name}")
    t = pd.DataFrame(lignes)
    t.to_csv(sortie / "instrumentation_tous_les_runs.csv", index=False, float_format="%.8g")
    colonnes = ["run", "temps_s", "memoire_gpu_pic_alloue_mio", "memoire_gpu_pic_reserve_mio", "parametres_generateur",
                "parametres_critique", "appareil", "critic_updates", "generator_updates", "points_de_courbe", "manquants"]
    (sortie / "instrumentation_tous_les_runs.md").write_text(
        f"# Instrumentation de {len(t)} runs (lue dans les runs ; empreinte de validation = P2 pour chacun)\n\n"
        + t[colonnes].to_markdown(index=False, floatfmt=".1f") + "\n", encoding="utf-8")
    pd.DataFrame(pertes).to_csv(sortie / "courbes" / "pertes_par_run.csv", index=False, float_format="%.8g")
    return t


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=chemins.RUNS_V2)
    parser.add_argument("--sortie", type=Path, default=chemins.RESULTATS_V2)
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    t = ecrire(args.runs, args.sortie)
    print(t[["run", "temps_s", "memoire_gpu_pic_alloue_mio", "parametres_generateur", "parametres_critique",
             "points_de_courbe", "manquants"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
