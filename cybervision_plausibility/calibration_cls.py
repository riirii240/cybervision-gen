"""Tâche 5 — calibration de λ_cls (0,1 / 0,5 / 1), seed 42, budget C2, au λ_plaus retenu à la tâche 3.

Règle de choix FIXÉE AVANT les runs (brief §2, tâche 5 ; écrite dans docs/journal_P3.md) :
  - λ_plaus n'est pas écrit en dur : il est lu dans `resultats/v2/calibration_lambda/choix.json`
    (sélection de la tâche 3) ; « B retenu » = le run désigné par ce fichier (A si λ_plaus = 0) ;
  - un λ_cls est ADMISSIBLE si distance de validation ≤ distance(A) × 1,10 (même seed, A-C2 réentraîné) ;
  - parmi les admissibles dont la pénalité de plausibilité de validation ≤ pénalité(B retenu) × 1,10
    ET dont la diversité (moyenne des classes rares) ≥ diversité(A) × 0,90 :
    on retient le meilleur RAPPEL MOYEN des classes rares (Bot, PortScan, DoS Slowhttptest) mesuré par la
    forêt aléatoire de fidélité (indépendante du classifieur auxiliaire) ;
  - égalité → plus petit λ_cls ; aucun candidat → λ_cls = 0 (B retenu), documenté.
Si la pénalité du λ_cls retenu dépasse celle de B retenu (même de moins de 10 %), le journal doit prévoir
l'essai de contrôle à λ_plaus voisin (brief tâche 5) : `controle_equilibre_requis` l'indique.

Mesure de fidélité (`mesurer_run`) : sur `latest.pt`, 5 000 flux générés par classe rare (graine 42,
même protocole que comparaison.py), reconnus ou non par la forêt de `comparaison.entrainer_juge`
(entraînée sur le train réel, référence = validation réelle). Diversité = ratio d'écart-type
généré / réel (espace normalisé), moyenné sur les 3 classes rares. Train et validation uniquement.

Commandes (depuis la racine du dépôt) :
    python cybervision_plausibility/calibration_cls.py plan
    python cybervision_plausibility/calibration_cls.py lancer --device cuda      # GPU : 3 runs
    python cybervision_plausibility/calibration_cls.py mesurer                   # CPU : p3_fidelite.json par run
    python cybervision_plausibility/calibration_cls.py selectionner              # CPU
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

DOSSIER = Path(__file__).resolve().parent
if str(DOSSIER) not in sys.path:
    sys.path.insert(0, str(DOSSIER))

import calibration_lambda as cl  # noqa: E402
from entrainement import CONFIGS, EMPREINTE_REFERENCE, RACINE, charger_config, lancer  # noqa: E402

BASE = CONFIGS / "calibration_cls" / "B_cls_c2.yaml"
LAMBDAS_CLS = (0.1, 0.5, 1.0)
SEED = 42
TOL_DISTANCE = 0.10          # distance ≤ distance(A) × 1,10
TOL_PENALITE = 0.10          # pénalité ≤ pénalité(B retenu) × 1,10
TOL_DIVERSITE = 0.10         # diversité ≥ diversité(A) × 0,90
CLASSES_RARES = ("Bot", "PortScan", "DoS Slowhttptest")
CHOIX_PLAUS = cl.SORTIE / "choix.json"
META_CLASSIFIEUR = DOSSIER / "resultats" / "v2" / "classifieur_auxiliaire" / "classifieur_auxiliaire.json"
RUNS = cl.RUNS
SORTIE = DOSSIER / "resultats" / "v2" / "calibration_cls"
FICHIER_FIDELITE = "p3_fidelite.json"


def nom_run_cls(lam_cls: float, seed: int = SEED) -> str:
    return f"B_cls_c2_lcls{str(lam_cls).replace('.', 'p')}_seed{seed}"


# ----------------------------------------------------------------------------
# Lecture automatique de la sélection de la tâche 3 et du classifieur gelé
# ----------------------------------------------------------------------------
def lire_choix_plausibilite(chemin: Path = CHOIX_PLAUS) -> dict[str, Any]:
    if not Path(chemin).is_file():
        raise FileNotFoundError(f"{chemin} absent : la sélection de λ_plaus (tâche 3) doit être faite avant la tâche 5.")
    choix = json.loads(Path(chemin).read_text(encoding="utf-8"))
    if "lambda_retenu" not in choix or "run" not in choix:
        raise ValueError(f"{chemin} : clés 'lambda_retenu' et 'run' attendues.")
    return choix


def sha_classifieur(chemin: Path = META_CLASSIFIEUR) -> str:
    return json.loads(Path(chemin).read_text(encoding="utf-8"))["sha256"]


def surcharges_cls(lam_cls: float, *, choix_plaus: Path = CHOIX_PLAUS, meta_classifieur: Path = META_CLASSIFIEUR
                   ) -> dict[str, Any]:
    """Surcharges P3 d'un run : λ_plaus (tâche 3), λ_cls et SHA-256 du classifieur gelé (jamais en dur)."""
    return {"plausibilite": {"lambda": float(lire_choix_plausibilite(choix_plaus)["lambda_retenu"])},
            "classification_auxiliaire": {"lambda": float(lam_cls), "sha256": sha_classifieur(meta_classifieur)}}


def config_cls(lam_cls: float, **kwargs) -> dict[str, Any]:
    """Config effective d'un run de la tâche 5 (C2 + λ_plaus retenu + λ_cls)."""
    return charger_config(BASE, surcharges=surcharges_cls(lam_cls, **kwargs))


def plan(run_root: Path = RUNS, **kwargs) -> list[str]:
    lignes = []
    for lam in LAMBDAS_CLS:
        c = config_cls(lam, **kwargs)
        lignes.append(f"B+cls λ_cls={lam} λ_plaus={c['plausibilite']['lambda']} seed {c['project']['seed']} "
                      f"-> {Path(run_root) / nom_run_cls(lam)}")
    return lignes


def lancer_cls(run_root: Path = RUNS, *, lambdas=LAMBDAS_CLS, critic_updates: int | None = None,
               device: str | None = None, **kwargs) -> list[Path]:
    """GPU : 3 runs, reprise des incomplets, runs terminés sautés."""
    run_root = Path(run_root)
    runs = []
    for lam in lambdas:
        run_dir = run_root / nom_run_cls(lam)
        etat = cl._etat_run(run_dir)
        if etat == "absent":
            lancer(BASE, surcharges=surcharges_cls(lam, **kwargs), run_root=run_root, run_name=run_dir.name,
                   seed=SEED, critic_updates=critic_updates, device=device)
        elif etat == "incomplet":
            lancer(resume_run=run_dir, device=device)
        runs.append(run_dir)
    return runs


# ----------------------------------------------------------------------------
# Mesure de fidélité et de diversité (CPU) : forêt de P4/étape 6, indépendante du classifieur auxiliaire
# ----------------------------------------------------------------------------
def mesurer_run(run_dir: Path, *, juge=None, reference=None) -> dict[str, Any]:
    """Écrit `p3_fidelite.json` : rappel RF par classe rare (flux générés), diversité, par `latest.pt`."""
    import numpy as np
    import comparaison as cp
    from entrainement import construire_modeles
    from cybervision_gan.training.train import load_checkpoint

    run_dir = Path(run_dir)
    config = yaml.safe_load((run_dir / "config_effective.yaml").read_text(encoding="utf-8"))
    schema, layout, labels, variables, cat, train_raw, train_scaled, val_scaled = reference or cp.charger_reference()
    juge = juge or cp.entrainer_juge(train_scaled, variables)
    tau = json.loads((cp.ARTEFACTS / "nn_thresholds.json").read_text(encoding="utf-8"))["tau_per_class"]
    generateur, _ = construire_modeles(config)
    etat = load_checkpoint(run_dir / "checkpoints" / "latest.pt", generateur, map_location="cpu")
    generateur.eval()
    normalise = cp.generer(generateur, config, labels, variables)
    fid = cp.taux_reconnaissance(juge, normalise, variables, run_dir.name)
    div = {l["classe"]: l["diversite_ratio_ecart_type"]
           for l in cp.par_classe_cible(normalise, train_scaled, variables, tau, run_dir.name)}
    resultat = {
        "run": run_dir.name, "critic_updates": int(etat["critic_updates"]),
        "protocole": "5000 flux générés par classe rare (graine 42), forêt entraînée sur le train réel",
        "rappel_rf_par_classe": {c: fid[c] for c in CLASSES_RARES},
        "rappel_rare_moyen": float(np.mean([fid[c] for c in CLASSES_RARES])),
        "rappel_rf_moyenne_11_classes": fid["moyenne_11_classes"],
        "diversite_par_classe": div,
        "diversite_rare_moyenne": float(np.mean([div[c] for c in CLASSES_RARES])),
        "reference_rf_validation_reelle": {c: v for c, v in cp.taux_reconnaissance(
            juge, val_scaled, variables, "val").items() if c in CLASSES_RARES},
    }
    (run_dir / FICHIER_FIDELITE).write_text(json.dumps(resultat, indent=2, ensure_ascii=False), encoding="utf-8")
    return resultat


# ----------------------------------------------------------------------------
# Sélection (CPU) : règle fixée avant les runs
# ----------------------------------------------------------------------------
def collecter_cls(run_dir: Path, *, empreinte: str = EMPREINTE_REFERENCE, seed: int = SEED) -> dict[str, Any]:
    """p3_validation.json (empreinte, seed, budget vérifiés) + p3_fidelite.json."""
    ligne = cl.collecter(Path(run_dir), empreinte=empreinte, seed=seed)
    fichier = Path(run_dir) / FICHIER_FIDELITE
    if not fichier.is_file():
        raise FileNotFoundError(f"{fichier} absent : lancer `calibration_cls.py mesurer` d'abord.")
    fid = json.loads(fichier.read_text(encoding="utf-8"))
    config = yaml.safe_load((Path(run_dir) / "config_effective.yaml").read_text(encoding="utf-8"))
    ligne["classification_lambda"] = float((config.get("classification_auxiliaire") or {}).get("lambda", 0.0))
    ligne["rappel_rare_moyen"] = fid["rappel_rare_moyen"]
    ligne["diversite_rare_moyenne"] = fid["diversite_rare_moyenne"]
    return ligne


def selectionner_cls(ligne_a: dict[str, Any], ligne_b: dict[str, Any], lignes_cls: list[dict[str, Any]], *,
                     tol_distance: float = TOL_DISTANCE, tol_penalite: float = TOL_PENALITE,
                     tol_diversite: float = TOL_DIVERSITE):
    """Tableau et λ_cls retenu. `ligne_b` = B retenu à la tâche 3 (A si λ_plaus = 0)."""
    d_a, div_a = ligne_a["val_distribution_distance"], ligne_a["diversite_rare_moyenne"]
    p_b = ligne_b["penalite_plausibilite"]
    seuil_d, seuil_p, seuil_div = d_a * (1 + tol_distance), p_b * (1 + tol_penalite), div_a * (1 - tol_diversite)
    lignes = []
    for ligne in sorted(lignes_cls, key=lambda r: r["classification_lambda"]):
        d, p, div = ligne["val_distribution_distance"], ligne["penalite_plausibilite"], ligne["diversite_rare_moyenne"]
        lignes.append({
            "run": ligne["run"], "lambda_cls": ligne["classification_lambda"],
            "lambda_plaus": ligne["plausibilite_lambda"],
            "distance_finale": d, "ecart_distance_A_relatif": d / d_a - 1.0,
            "penalite_validation": p, "variation_penalite_vs_B": (p / p_b - 1.0) if p_b else math.nan,
            "rappel_rare_moyen": ligne["rappel_rare_moyen"], "diversite_rare_moyenne": div,
            "variation_diversite_vs_A": div / div_a - 1.0,
            "admissible": d <= seuil_d, "penalite_ok": p <= seuil_p, "diversite_ok": div >= seuil_div,
        })
    tableau = pd.DataFrame(lignes)
    tableau["candidat"] = tableau["admissible"] & tableau["penalite_ok"] & tableau["diversite_ok"]
    candidats = tableau[tableau["candidat"]].copy()
    if candidats.empty:
        choix = {"lambda_cls_retenu": 0.0, "run": ligne_b["run"],
                 "raison": "aucun λ_cls ne satisfait distance ≤ 1,10 × A, pénalité ≤ 1,10 × B retenu et "
                           "diversité ≥ 0,90 × A : λ_cls = 0 (B retenu)",
                 "controle_equilibre_requis": False}
    else:
        candidats["_rappel"] = candidats["rappel_rare_moyen"].round(12)       # égalité à 1e-12 près
        meilleur = candidats.sort_values(["_rappel", "lambda_cls"], ascending=[False, True]).iloc[0]
        choix = {"lambda_cls_retenu": float(meilleur["lambda_cls"]), "run": meilleur["run"],
                 "rappel_rare_moyen": float(meilleur["rappel_rare_moyen"]),
                 "rappel_rare_moyen_B_retenu": ligne_b.get("rappel_rare_moyen"),
                 "penalite_validation": float(meilleur["penalite_validation"]),
                 "variation_penalite_vs_B": float(meilleur["variation_penalite_vs_B"]),
                 "controle_equilibre_requis": bool(meilleur["penalite_validation"] > p_b)}
    tableau["retenu"] = tableau["run"].eq(choix["run"])
    choix.update({"regle": "admissible si distance ≤ 1,10 × distance(A) ; parmi les admissibles dont la pénalité ≤ "
                           "1,10 × pénalité(B retenu) et dont la diversité ≥ 0,90 × diversité(A), meilleur rappel "
                           "moyen des classes rares (RF de fidélité, validation) ; égalité : plus petit λ_cls ; "
                           "aucun : λ_cls = 0",
                  "distance_A": d_a, "seuil_distance": seuil_d, "penalite_B_retenu": p_b, "seuil_penalite": seuil_p,
                  "diversite_A": div_a, "seuil_diversite": seuil_div, "B_retenu": ligne_b["run"]})
    return tableau, choix


def ecrire_resultats(tableau: pd.DataFrame, choix: dict[str, Any], sortie: Path = SORTIE) -> None:
    sortie.mkdir(parents=True, exist_ok=True)
    tableau.to_csv(sortie / "tableau.csv", index=False, float_format="%.6g")
    (sortie / "choix.json").write_text(json.dumps(choix, indent=2, ensure_ascii=False), encoding="utf-8")
    texte = ["# Tâche 5 — calibration de λ_cls (seed 42, budget C2)", "", f"Règle (fixée avant les runs) : {choix['regle']}.",
             f"B retenu (tâche 3) : {choix['B_retenu']}. Seuils : distance ≤ {choix['seuil_distance']:.5f}, pénalité ≤ "
             f"{choix['seuil_penalite']:.5g}, diversité ≥ {choix['seuil_diversite']:.4f}.",
             "Une seule seed : résultat non définitif. Validation de DoS Slowhttptest bruitée (161 flux).", "",
             tableau.to_markdown(index=False, floatfmt=".5g"), "",
             f"**λ_cls retenu : {choix['lambda_cls_retenu']}**" + (f" ({choix['raison']})" if "raison" in choix else "")]
    (sortie / "tableau.md").write_text("\n".join(texte) + "\n", encoding="utf-8")


def selection_depuis_runs(run_root: Path = RUNS, *, lambdas=LAMBDAS_CLS, empreinte: str = EMPREINTE_REFERENCE,
                          seed: int = SEED, sortie: Path = SORTIE, choix_plaus: Path = CHOIX_PLAUS):
    run_root = Path(run_root)
    choix_b = lire_choix_plausibilite(choix_plaus)
    ligne_a = collecter_cls(run_root / cl.nom_run_a(seed), empreinte=empreinte, seed=seed)
    ligne_b = collecter_cls(run_root / choix_b["run"], empreinte=empreinte, seed=seed)
    lignes = [collecter_cls(run_root / nom_run_cls(lam, seed), empreinte=empreinte, seed=seed) for lam in lambdas]
    tableau, choix = selectionner_cls(ligne_a, ligne_b, lignes)
    ecrire_resultats(tableau, choix, sortie)
    return tableau, choix


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Tâche 5 : calibration de λ_cls.")
    parser.add_argument("commande", choices=("plan", "lancer", "mesurer", "selectionner"))
    parser.add_argument("--run-root", type=Path, default=RUNS)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--sortie", type=Path, default=SORTIE)
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if args.commande == "plan":
        print("\n".join(plan(args.run_root)))
    elif args.commande == "lancer":
        for run in lancer_cls(args.run_root, device=args.device):
            print(f"Run : {run}")
    elif args.commande == "mesurer":
        choix_b = lire_choix_plausibilite()
        noms = [cl.nom_run_a(SEED), choix_b["run"]] + [nom_run_cls(l) for l in LAMBDAS_CLS]
        import comparaison as cp
        reference = cp.charger_reference()                       # une seule forêt pour tous les runs
        juge = cp.entrainer_juge(reference[6], reference[3])
        for nom in dict.fromkeys(noms):
            print(json.dumps(mesurer_run(args.run_root / nom, juge=juge, reference=reference),
                             indent=2, ensure_ascii=False))
    else:
        tableau, choix = selection_depuis_runs(args.run_root, sortie=args.sortie)
        print(tableau.to_string(index=False))
        print(json.dumps(choix, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
