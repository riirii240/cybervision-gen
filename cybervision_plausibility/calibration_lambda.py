"""Tâche 3 — calibration de λ_plaus (0,03 / 0,1 / 0,3), seed 42, budget C2, λ_cls = 0.

Règle de choix FIXÉE AVANT les runs (brief §2, tâche 3 ; écrite dans docs/journal_P3.md) :
  - référence : A-C2 réentraîné sur les données P1, seed 42, `latest.pt` au budget final ;
  - un λ est ADMISSIBLE si sa distance de validation finale ≤ distance(A) × 1,10 ;
  - parmi les admissibles qui RÉDUISENT la pénalité de plausibilité de validation par rapport à A
    (pénalité(B) < pénalité(A)), on retient la pénalité la plus faible ;
  - égalité : le plus petit λ ; aucun : λ = 0 (A), documenté « aucune pénalité bénéfique ».
Tous les runs doivent avoir l'empreinte de validation de référence (données P1), la seed 42 et le
budget atteint (C et G) ; sinon la sélection s'arrête. Mesures : `p3_validation.json` (latest.pt).
L'écart à A-C2 de P2 (0,10477, autres données) est rapporté pour information, il ne sert pas au choix.

Commandes (depuis la racine du dépôt) :
    python cybervision_plausibility/calibration_lambda.py plan
    python cybervision_plausibility/calibration_lambda.py lancer --device cuda      # GPU : A 42/43 + 3 λ
    python cybervision_plausibility/calibration_lambda.py selectionner
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import yaml

DOSSIER = Path(__file__).resolve().parent
if str(DOSSIER) not in sys.path:
    sys.path.insert(0, str(DOSSIER))

import chemins  # noqa: E402
from entrainement import (  # noqa: E402
    CONFIGS, RACINE, bilan_validation, charger_config, empreinte_attendue, lancer,
)
from cybervision_gan.experiments.runner import run_experiment  # noqa: E402

C2 = RACINE / "cybervision_gan" / "configs" / "model_a_calibration_small.yaml"
LAMBDAS = (0.03, 0.1, 0.3)
CONFIGS_LAMBDA = {lam: CONFIGS / "calibration_lambda" / f"B_c2_lambda{str(lam).replace('.', 'p')}.yaml"
                  for lam in LAMBDAS}
SEED = 42
SEEDS_A = (42, 43)                     # plan GPU §1 (A-C2 réentraîné, référence et seed 43)
TOLERANCE = 0.10                       # distance(B) ≤ distance(A) × (1 + TOLERANCE)
DISTANCE_A_P2 = 0.10477                # A-C2 de P2, seed 42 (données Kaggle privées) : information
RUNS = chemins.RUNS_V2
SORTIE = chemins.RESULTATS_V2 / "calibration_lambda"


def nom_run_a(seed: int) -> str:
    return f"A_c2_seed{seed}"


def nom_run_b(lam: float, seed: int = SEED) -> str:
    return f"B_c2_lambda{str(lam).replace('.', 'p')}_seed{seed}"


# ----------------------------------------------------------------------------
# Lancement (GPU) : reprend un run interrompu, saute un run terminé
# ----------------------------------------------------------------------------
def _etat_run(run_dir: Path) -> str:
    """'absent', 'termine' (budget atteint + p3_validation.json) ou 'incomplet'."""
    if not run_dir.exists():
        return "absent"
    latest = run_dir / "checkpoints" / "latest.pt"
    if not latest.is_file():
        raise RuntimeError(f"{run_dir} existe sans checkpoint : à examiner à la main (non supprimé).")
    config = yaml.safe_load((run_dir / "config_effective.yaml").read_text(encoding="utf-8"))
    etat = torch.load(latest, map_location="cpu", weights_only=False)
    fini = int(etat["critic_updates"]) >= int(config["training"]["critic_updates_budget"])
    return "termine" if fini and (run_dir / "p3_validation.json").is_file() else "incomplet"


def lancer_reference_a(run_root: Path, seed: int, *, config: Path = C2, critic_updates: int | None = None,
                       device: str | None = None) -> Path:
    """A-C2 réentraîné avec le runner de P2 (config C2 exacte), puis p3_validation.json."""
    run_dir = run_root / nom_run_a(seed)
    etat = _etat_run(run_dir)
    if etat == "absent":
        run_experiment(config, run_root=run_root, run_name=run_dir.name, seed=seed,
                       critic_updates=critic_updates, device=device)
    elif etat == "incomplet":
        run_experiment(config, run_root=run_root, resume_run=run_dir, device=device)
    if etat != "termine":
        config_run = yaml.safe_load((run_dir / "config_effective.yaml").read_text(encoding="utf-8"))
        bilan_validation(run_dir, config_run)
    return run_dir


def lancer_lambda(run_root: Path, lam: float, *, config: Path | None = None, seed: int = SEED,
                  critic_updates: int | None = None, device: str | None = None) -> Path:
    """B à λ_plaus = lam (runner P3 = runner P2 + pénalité) ; écrit p3_validation.json."""
    run_dir = run_root / nom_run_b(lam, seed)
    etat = _etat_run(run_dir)
    if etat == "absent":
        lancer(config or CONFIGS_LAMBDA[lam], run_root=run_root, run_name=run_dir.name, seed=seed,
               critic_updates=critic_updates, device=device)
    elif etat == "incomplet":
        lancer(resume_run=run_dir, device=device)
    return run_dir


def lancer_calibration(run_root: Path = RUNS, *, seeds_a=SEEDS_A, lambdas=LAMBDAS, config_a: Path = C2,
                       configs_b: dict[float, Path] | None = None, critic_updates: int | None = None,
                       device: str | None = None) -> list[Path]:
    run_root = Path(run_root)
    runs = [lancer_reference_a(run_root, s, config=config_a, critic_updates=critic_updates, device=device)
            for s in seeds_a]
    runs += [lancer_lambda(run_root, lam, config=(configs_b or {}).get(lam), critic_updates=critic_updates,
                           device=device) for lam in lambdas]
    return runs


# ----------------------------------------------------------------------------
# Sélection (CPU) : contrôles + règle fixée avant les runs
# ----------------------------------------------------------------------------
def collecter(run_dir: Path, *, empreinte: str, seed: int) -> dict[str, Any]:
    """Lit p3_validation.json et vérifie empreinte, seed et budget (C et G) du run."""
    bilan = json.loads((run_dir / "p3_validation.json").read_text(encoding="utf-8"))
    config = yaml.safe_load((run_dir / "config_effective.yaml").read_text(encoding="utf-8"))
    budget = int(config["training"]["critic_updates_budget"])
    attendu_g = budget // int(config["training"]["n_critic"])
    erreurs = []
    if bilan["validation_protocol_sha256"] != empreinte:
        erreurs.append(f"empreinte {bilan['validation_protocol_sha256'][:8]}… ≠ {empreinte[:8]}…")
    if int(config["project"]["seed"]) != seed:
        erreurs.append(f"seed {config['project']['seed']} ≠ {seed}")
    if (bilan["critic_updates"], bilan["generator_updates"]) != (budget, attendu_g):
        erreurs.append(f"budget {bilan['critic_updates']} C / {bilan['generator_updates']} G "
                       f"≠ {budget} / {attendu_g}")
    if erreurs:
        raise ValueError(f"{run_dir.name} : " + " ; ".join(erreurs))
    return {"run": run_dir.name, **bilan}


def selectionner(ligne_a: dict[str, Any], lignes_b: list[dict[str, Any]], *,
                 tolerance: float = TOLERANCE, distance_a_p2: float = DISTANCE_A_P2):
    """Tableau de calibration et λ retenu selon la règle fixée avant les runs."""
    d_a, p_a = ligne_a["val_distribution_distance"], ligne_a["penalite_plausibilite"]
    seuil = d_a * (1.0 + tolerance)
    lignes = []
    for ligne in [ligne_a] + sorted(lignes_b, key=lambda r: r["plausibilite_lambda"]):
        d, p = ligne["val_distribution_distance"], ligne["penalite_plausibilite"]
        est_a = ligne is ligne_a
        lignes.append({
            "run": ligne["run"],
            "lambda_plaus": ligne["plausibilite_lambda"],
            "distance_finale": d,
            "ecart_distance_A": d - d_a,
            "ecart_distance_A_relatif": d / d_a - 1.0,
            "ecart_distance_A_P2": d - distance_a_p2,
            "penalite_validation": p,
            "reduction_penalite_vs_A": (p_a - p) / p_a,
            "admissible": None if est_a else d <= seuil,
            **{k: v for k, v in ligne.items() if k.startswith("penalite_") and k != "penalite_plausibilite"},
        })
    tableau = pd.DataFrame(lignes)
    candidats = tableau[(tableau["admissible"] == True)  # noqa: E712  (la ligne A a admissible = None)
                        & (tableau["penalite_validation"] < p_a)]
    if candidats.empty:
        meilleur = tableau.iloc[0]                       # repli : λ = 0, c'est-à-dire A
        choix = {"lambda_retenu": 0.0, "run": meilleur["run"],
                 "raison": "aucune pénalité bénéfique (aucun λ admissible ne réduit la pénalité de A) : "
                           "λ = 0 retenu"}
    else:
        meilleur = candidats.sort_values(["penalite_validation", "lambda_plaus"], ascending=[True, True]).iloc[0]
        choix = {"lambda_retenu": float(meilleur["lambda_plaus"]), "run": meilleur["run"]}
    choix.update({"penalite_validation": float(meilleur["penalite_validation"]),
                  "reduction_penalite_vs_A": float(meilleur["reduction_penalite_vs_A"]),
                  "distance_finale": float(meilleur["distance_finale"])})
    tableau["retenu"] = tableau["run"].eq(choix["run"])
    choix.update({"regle": f"admissible si distance ≤ distance(A) × {1 + tolerance:.2f} ; parmi les admissibles "
                           "qui réduisent la pénalité de A, pénalité de validation la plus faible ; égalité : "
                           "plus petit λ ; aucun : λ = 0 (aucune pénalité bénéfique)",
                  "distance_A": d_a, "seuil_distance": seuil, "penalite_A": p_a,
                  "distance_A_P2_information": distance_a_p2})
    return tableau, choix


def ecrire_resultats(tableau: pd.DataFrame, choix: dict[str, Any], sortie: Path = SORTIE) -> None:
    sortie.mkdir(parents=True, exist_ok=True)
    tableau.to_csv(sortie / "tableau.csv", index=False, float_format="%.6g")
    (sortie / "choix.json").write_text(json.dumps(choix, indent=2, ensure_ascii=False), encoding="utf-8")
    colonnes = ["run", "lambda_plaus", "distance_finale", "ecart_distance_A_relatif", "ecart_distance_A_P2",
                "penalite_validation", "reduction_penalite_vs_A", "admissible", "retenu"]
    texte = [
        "# Tâche 3 — calibration de λ_plaus (seed 42, budget C2, λ_cls = 0)",
        "",
        f"Règle (fixée avant les runs) : {choix['regle']}.",
        f"Seuil de distance : {choix['seuil_distance']:.5f} (A réentraîné : {choix['distance_A']:.5f}).",
        f"A-C2 de P2 (autres données, information) : {choix['distance_A_P2_information']}.",
        "Une seule seed : résultat non définitif. Validation de DoS Slowhttptest bruitée (161 flux).",
        "",
        tableau[colonnes].to_markdown(index=False, floatfmt=".5g"),
        "",
        f"**λ retenu : {choix['lambda_retenu']}**" + (f" ({choix['raison']})" if "raison" in choix else ""),
    ]
    (sortie / "tableau.md").write_text("\n".join(texte) + "\n", encoding="utf-8")


def selection_depuis_runs(run_root: Path = RUNS, *, lambdas=LAMBDAS, empreinte: str | None = None,
                          seed: int = SEED, sortie: Path = SORTIE):
    run_root = Path(run_root)
    empreinte = empreinte or empreinte_attendue()           # Linux : empreinte de P2 ; Windows : contrôle local
    ligne_a = collecter(run_root / nom_run_a(seed), empreinte=empreinte, seed=seed)
    lignes_b = [collecter(run_root / nom_run_b(lam, seed), empreinte=empreinte, seed=seed) for lam in lambdas]
    tableau, choix = selectionner(ligne_a, lignes_b)
    ecrire_resultats(tableau, choix, sortie)
    return tableau, choix


def plan(run_root: Path = RUNS) -> list[str]:
    lignes = [f"A-C2 seed {s} (runner P2, {C2.relative_to(RACINE).as_posix()}) -> {run_root / nom_run_a(s)}"
              for s in SEEDS_A]
    for lam in LAMBDAS:
        config = charger_config(CONFIGS_LAMBDA[lam])
        lignes.append(f"B λ_plaus={lam} seed {config['project']['seed']} "
                      f"({CONFIGS_LAMBDA[lam].relative_to(RACINE).as_posix()}) -> {run_root / nom_run_b(lam)}")
    return lignes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Tâche 3 : calibration de λ_plaus.")
    parser.add_argument("commande", choices=("plan", "lancer", "selectionner"))
    parser.add_argument("--run-root", type=Path, default=RUNS)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--sortie", type=Path, default=SORTIE)
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):          # consoles Windows (cp1252) : λ, ≤
        sys.stdout.reconfigure(encoding="utf-8")
    if args.commande == "plan":
        print("\n".join(plan(args.run_root)))
    elif args.commande == "lancer":
        for run in lancer_calibration(args.run_root, device=args.device):
            print(f"Run : {run}")
    else:
        tableau, choix = selection_depuis_runs(args.run_root, sortie=args.sortie)
        print(tableau.to_string(index=False))
        print(json.dumps(choix, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
