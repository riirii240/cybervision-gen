"""Tâches 6 et 7 — variantes de comparaison : C_proj, C_proj + aux (ablation) et B_recon. Seed 42, budget C2.

Les valeurs P3 ne sont JAMAIS écrites en dur dans les configs : elles sont lues dans les fichiers de sélection.
  - λ_plaus : resultats/v2/calibration_lambda/choix.json  (`lambda_retenu`, tâche 3) ;
  - λ_cls   : resultats/v2/calibration_cls/choix.json     (`lambda_cls_retenu`, tâche 5) ;
  - SHA-256 du classifieur gelé : resultats/v2/classifieur_auxiliaire/classifieur_auxiliaire.json.
Fichier absent ⇒ arrêt avec message (FileNotFoundError). λ_cls retenu = 0 ⇒ `C_proj + aux` n'a pas de sens
(identique à C_proj) : ValueError, à documenter plutôt que de lancer un run redondant.

Variantes (un facteur de plus que B retenu, ou que B retenu + aux pour l'ablation) :
  C_proj      : B retenu (λ_plaus) + critique à projection ;
  C_proj_aux  : C_proj + classification auxiliaire (λ_cls retenu) ;
  B_recon     : B retenu (λ_plaus) + couche de reconstruction (reconstruction.py).

    python cybervision_plausibility/variantes.py plan
    python cybervision_plausibility/variantes.py lancer --device cuda      # GPU
    python cybervision_plausibility/variantes.py mesurer                   # CPU : p3_fidelite.json par run
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

DOSSIER = Path(__file__).resolve().parent
if str(DOSSIER) not in sys.path:
    sys.path.insert(0, str(DOSSIER))

import calibration_cls as cc  # noqa: E402
import calibration_lambda as cl  # noqa: E402
from entrainement import CONFIGS, charger_config, lancer  # noqa: E402

SEED = 42
CHOIX_CLS = cc.SORTIE / "choix.json"
RUNS = cl.RUNS
VARIANTES = {"C_proj": CONFIGS / "C_proj_c2.yaml",
             "C_proj_aux": CONFIGS / "C_proj_aux_c2.yaml",
             "B_recon": CONFIGS / "B_recon_c2.yaml"}


def nom_run(variante: str, seed: int = SEED) -> str:
    return f"{variante}_c2_seed{seed}"


def lire_lambda_cls(chemin: Path = CHOIX_CLS) -> float:
    if not Path(chemin).is_file():
        raise FileNotFoundError(f"{chemin} absent : la sélection de λ_cls (tâche 5) doit être faite avant C_proj + aux.")
    choix = json.loads(Path(chemin).read_text(encoding="utf-8"))
    if "lambda_cls_retenu" not in choix:
        raise ValueError(f"{chemin} : clé 'lambda_cls_retenu' attendue.")
    return float(choix["lambda_cls_retenu"])


def surcharges(variante: str, *, choix_plaus: Path = cc.CHOIX_PLAUS, choix_cls: Path = CHOIX_CLS,
               meta_classifieur: Path = cc.META_CLASSIFIEUR) -> dict[str, Any]:
    if variante not in VARIANTES:
        raise ValueError(f"Variante inconnue : {variante!r} (attendu : {sorted(VARIANTES)}).")
    s: dict[str, Any] = {"plausibilite": {"lambda": float(cc.lire_choix_plausibilite(choix_plaus)["lambda_retenu"])}}
    if variante == "C_proj_aux":
        lam_cls = lire_lambda_cls(choix_cls)
        if lam_cls <= 0:
            raise ValueError("λ_cls retenu = 0 : C_proj + aux serait identique à C_proj (ablation sans objet).")
        s["classification_auxiliaire"] = {"lambda": lam_cls, "sha256": cc.sha_classifieur(meta_classifieur)}
    return s


def config_variante(variante: str, **kwargs) -> dict[str, Any]:
    return charger_config(VARIANTES[variante], surcharges=surcharges(variante, **kwargs))


def plan(run_root: Path = RUNS, variantes=tuple(VARIANTES), **kwargs) -> list[str]:
    lignes = []
    for v in variantes:
        c = config_variante(v, **kwargs)
        lignes.append(f"{v} λ_plaus={c['plausibilite']['lambda']} "
                      f"λ_cls={(c.get('classification_auxiliaire') or {}).get('lambda', 0.0)} "
                      f"critique={c['model'].get('critique', 'concat')} "
                      f"reconstruction={bool((c.get('reconstruction') or {}).get('actif', False))} "
                      f"seed {c['project']['seed']} -> {Path(run_root) / nom_run(v)}")
    return lignes


def lancer_variantes(run_root: Path = RUNS, *, variantes=tuple(VARIANTES), critic_updates: int | None = None,
                     device: str | None = None, **kwargs) -> list[Path]:
    """GPU : un run par variante, reprise des incomplets, runs terminés sautés."""
    runs = []
    for v in variantes:
        run_dir = Path(run_root) / nom_run(v)
        etat = cl._etat_run(run_dir)
        if etat == "absent":
            lancer(VARIANTES[v], surcharges=surcharges(v, **kwargs), run_root=run_root, run_name=run_dir.name,
                   seed=SEED, critic_updates=critic_updates, device=device)
        elif etat == "incomplet":
            lancer(resume_run=run_dir, device=device)
        runs.append(run_dir)
    return runs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Tâches 6-7 : C_proj, C_proj + aux, B_recon.")
    parser.add_argument("commande", choices=("plan", "lancer", "mesurer"))
    parser.add_argument("--run-root", type=Path, default=RUNS)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--variantes", nargs="+", choices=sorted(VARIANTES), default=list(VARIANTES))
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if args.commande == "plan":
        print("\n".join(plan(args.run_root, args.variantes)))
    elif args.commande == "lancer":
        for run in lancer_variantes(args.run_root, variantes=args.variantes, device=args.device):
            print(f"Run : {run}")
    else:
        import comparaison as cp
        reference = cp.charger_reference()
        juge = cp.mesures_generation.entrainer_juge(reference[6], reference[3])
        for v in args.variantes:
            print(json.dumps(cc.mesurer_run(args.run_root / nom_run(v), juge=juge, reference=reference),
                             indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
