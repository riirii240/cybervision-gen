"""Complément de confirmation en seed 43 — HORS RÈGLE DE SÉLECTION.

Trois runs (config C2, budget 10 000 C / 2 000 G, seed 43, mêmes données et validation que les runs de seed 42) :
  - B au λ_plaus retenu (lu dans `calibration_lambda/choix.json`) : le comparateur de seed 43 des deux autres ;
  - C_aux avec λ_cls = 0,1 : le seul candidat de la tâche 5 rejeté à la marge (distance dépassée de 0,78 % du seuil) ;
  - C_aux avec λ_cls = 1,0 : la fidélité RF la plus élevée de la tâche 5.

Ce complément confirme (ou infirme) en seed 43 un résultat négatif observé en seed 42. Il ne sélectionne rien :
`calibration_lambda/choix.json`, `calibration_cls/choix.json` et `variante_retenue.json` ne sont ni lus pour être recalculés
ni écrits (leur SHA-256 est relevé avant et après, et le complément s'arrête si l'un a changé). Les seuils de la règle de la
tâche 5 sont seulement RAPPELÉS dans le tableau, à titre indicatif, avec A et B de seed 43 comme références.

    python cybervision_plausibility/complement_seed43.py plan
    python cybervision_plausibility/complement_seed43.py lancer --device cuda     # GPU : 3 runs, ~7 min sur T4
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

DOSSIER = Path(__file__).resolve().parent
if str(DOSSIER) not in sys.path:
    sys.path.insert(0, str(DOSSIER))

import calibration_cls as cc  # noqa: E402
import calibration_lambda as cl  # noqa: E402
import chemins  # noqa: E402
import regime_reduit as rr  # noqa: E402
from entrainement import empreinte_attendue, lancer  # noqa: E402

SEED = 43
LAMBDAS_CLS_COMPLEMENT = (0.1, 1.0)
SORTIE = chemins.RESULTATS_V2 / "complement_seed43"
ETIQUETTE = "complément de confirmation, hors règle de sélection"


def fichiers_figes() -> list[Path]:
    """Choix déjà écrits : ils ne doivent pas changer."""
    return [cl.SORTIE / "choix.json", cc.SORTIE / "choix.json", rr.VARIANTE_RETENUE]


def empreintes_fichiers(fichiers: list[Path] | None = None) -> dict[str, str | None]:
    sortie = {}
    for f in fichiers or fichiers_figes():
        sortie[f.name if f.parent.name not in ("calibration_lambda", "calibration_cls")
               else f"{f.parent.name}/{f.name}"] = hashlib.sha256(f.read_bytes()).hexdigest() if f.is_file() else None
    return sortie


def definition_runs(choix_plaus: Path = cc.CHOIX_PLAUS) -> list[dict[str, Any]]:
    """Les 3 runs : nom, config P3, surcharges. λ_plaus lu, jamais en dur."""
    lam_plaus = float(cc.lire_choix_plausibilite(choix_plaus)["lambda_retenu"])
    if lam_plaus <= 0:
        raise ValueError("λ_plaus retenu = 0 : B = A, le complément B n'a pas de sens (à documenter).")
    runs = [{"modele": "B", "nom": cl.nom_run_b(lam_plaus, SEED), "config": rr.CONFIGS / "B_c2.yaml",
             "surcharges": {"plausibilite": {"lambda": lam_plaus}}}]
    for lam in LAMBDAS_CLS_COMPLEMENT:
        runs.append({"modele": f"C_aux_l{str(lam).replace('.', 'p')}", "nom": cc.nom_run_cls(lam, SEED), "config": cc.BASE,
                     "surcharges": cc.surcharges_cls(lam, choix_plaus=choix_plaus)})
    return runs


def noms_a_mesurer(choix_plaus: Path = cc.CHOIX_PLAUS) -> list[str]:
    return [cl.nom_run_a(SEED)] + [r["nom"] for r in definition_runs(choix_plaus)]


def plan(run_root: Path = cl.RUNS) -> list[str]:
    return [f"{ETIQUETTE} : {r['modele']} seed {SEED} -> {Path(run_root) / r['nom']}" for r in definition_runs()]


def lancer_complement(run_root: Path = cl.RUNS, *, critic_updates: int | None = None, device: str | None = None,
                      choix_plaus: Path = cc.CHOIX_PLAUS) -> list[Path]:
    """GPU : reprend les runs incomplets, saute les runs terminés. Ne touche à aucun fichier de choix."""
    avant = empreintes_fichiers()
    runs = []
    for r in definition_runs(choix_plaus):
        run_dir = Path(run_root) / r["nom"]
        etat = cl._etat_run(run_dir)
        if etat == "absent":
            lancer(r["config"], surcharges=r["surcharges"], run_root=run_root, run_name=r["nom"], seed=SEED,
                   critic_updates=critic_updates, device=device)
        elif etat == "incomplet":
            lancer(resume_run=run_dir, device=device)
        runs.append(run_dir)
    if empreintes_fichiers() != avant:
        raise RuntimeError("Un fichier de choix a changé pendant le complément : interdit (hors règle de sélection).")
    return runs


def tableau(run_root: Path = cl.RUNS, *, empreinte: str | None = None, choix_plaus: Path = cc.CHOIX_PLAUS) -> pd.DataFrame:
    """Seed 43 (runs du complément) face aux mêmes runs de seed 42 ; seuils de la règle rappelés (indicatif)."""
    empreinte = empreinte or empreinte_attendue()
    run_root = Path(run_root)
    defs = definition_runs(choix_plaus)
    lignes = []
    for seed in (42, SEED):
        a = cc.collecter_cls(run_root / cl.nom_run_a(seed), empreinte=empreinte, seed=seed)
        b_nom = defs[0]["nom"].replace(f"_seed{SEED}", f"_seed{seed}")
        b = cc.collecter_cls(run_root / b_nom, empreinte=empreinte, seed=seed)
        for modele, nom in [("A", cl.nom_run_a(seed)), ("B", b_nom)] + [
                (r["modele"], r["nom"].replace(f"_seed{SEED}", f"_seed{seed}")) for r in defs[1:]]:
            ligne = a if modele == "A" else b if modele == "B" else cc.collecter_cls(
                run_root / nom, empreinte=empreinte, seed=seed)
            d, p, div = ligne["val_distribution_distance"], ligne["penalite_plausibilite"], ligne["diversite_rare_moyenne"]
            lignes.append({
                "seed": seed, "modele": modele, "run": nom,
                "distance_finale": d, "distance_sur_A": d / a["val_distribution_distance"],
                "penalite_validation": p, "penalite_sur_B": p / b["penalite_plausibilite"],
                "diversite_rare_moyenne": div, "diversite_sur_A": div / a["diversite_rare_moyenne"],
                "rappel_rare_moyen": ligne["rappel_rare_moyen"],
                "indicatif_distance_ok": d <= a["val_distribution_distance"] * (1 + cc.TOL_DISTANCE),
                "indicatif_penalite_ok": p <= b["penalite_plausibilite"] * (1 + cc.TOL_PENALITE),
                "indicatif_diversite_ok": div >= a["diversite_rare_moyenne"] * (1 - cc.TOL_DIVERSITE)})
    return pd.DataFrame(lignes)


def ecrire(run_root: Path = cl.RUNS, sortie: Path = SORTIE, *, empreinte: str | None = None,
           choix_plaus: Path = cc.CHOIX_PLAUS) -> pd.DataFrame:
    sortie = Path(sortie)
    sortie.mkdir(parents=True, exist_ok=True)
    t = tableau(run_root, empreinte=empreinte, choix_plaus=choix_plaus)
    t.to_csv(sortie / "tableau.csv", index=False, float_format="%.6g")
    texte = [f"# Seed 43 — {ETIQUETTE}", "",
             "Ce tableau ne sélectionne rien : `choix.json` (tâches 3 et 5) et `variante_retenue.json` sont inchangés "
             "(SHA-256 relevés dans `fichiers_figes.json`). Les colonnes `indicatif_*` rappellent les seuils de la règle de "
             "la tâche 5 avec A et B de la même seed comme références ; elles ne décident de rien. Une seed de plus ne "
             "rend pas le résultat définitif. Validation de DoS Slowhttptest bruitée (161 flux).", "",
             t.to_markdown(index=False, floatfmt=".5g")]
    (sortie / "tableau.md").write_text("\n".join(texte) + "\n", encoding="utf-8")
    (sortie / "fichiers_figes.json").write_text(json.dumps(empreintes_fichiers(), indent=2), encoding="utf-8")
    return t


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("commande", choices=("plan", "lancer", "tableau"))
    parser.add_argument("--run-root", type=Path, default=cl.RUNS)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if args.commande == "plan":
        print("\n".join(plan(args.run_root)))
    elif args.commande == "lancer":
        for run in lancer_complement(args.run_root, device=args.device):
            print(f"Run : {run}")
    else:
        print(ecrire(args.run_root).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
