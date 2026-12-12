"""Plan B : réévaluer les `latest.pt` A-C2 de P2 avec NOTRE protocole de validation.

Rôle depuis la décision du 12/12 (journal) : CONTRÔLE seulement. La référence A est réentraînée sur
les données P1 ; les `latest.pt` de P2 sont réévalués ici avec `--sans-condition` (dataset Kaggle de P2
privé : condition « ordre seul » invérifiable) pour rapporter l'écart avec nos distances A.

Contexte : l'empreinte du protocole de validation de P2 (`82563aec…`) diffère de la nôtre
(`91d9107b…`) parce que nos copies de `val_scaled.parquet` diffèrent. Si la différence n'est QUE
l'ordre des lignes (mêmes valeurs, mêmes labels), A-C2 a été entraîné sur les mêmes données que nos
runs ; on peut alors comparer A, B et C sur une même base en réévaluant les checkpoints de P2 avec
notre protocole (mêmes métriques que `p3_validation.json` des runs P3 : distance de validation de P2
et pénalité de plausibilité, sur `latest.pt`).

Garde-fous :
  - condition « ordre seul » : les empreintes de contenu de P2 (`outils/empreinte_donnees.py`,
    champs `contenu_valeurs_triees_par_row_uid` et `contenu_labels_tries_par_row_uid`, lancé par P2
    sur ses parquet) doivent être identiques aux nôtres ; sinon le script s'arrête. `--sans-condition`
    permet un calcul exploratoire, marqué « condition non vérifiée » ;
  - SHA-256 de chaque checkpoint vérifié avant chargement ; config = C2 (modèle, entraînement,
    validation) ; budget 10 000 C / 2 000 G atteint ;
  - lecture seule : aucun fichier de P2 n'est modifié ; seul le JSON de sortie est écrit.

Exemple (NE PAS lancer avant d'avoir les empreintes de contenu de P2) :
    python cybervision_plausibility/outils/reevaluer_reference_p2.py \
        --contenu-p2 <contenu_valeurs_triees_par_row_uid de P2> --labels-p2 <contenu_labels_tries_par_row_uid de P2>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import torch
import yaml

OUTILS = Path(__file__).resolve().parent
if str(OUTILS.parent) not in sys.path:
    sys.path.insert(0, str(OUTILS.parent))

from entrainement import RACINE, penalite_sur_protocole, protocole_validation  # noqa: E402
from penalites import PenalitesPlausibilite  # noqa: E402
from cybervision_gan.experiments.runner import build_models  # noqa: E402
from cybervision_gan.training.train import _read_checkpoint  # noqa: E402
from cybervision_gan.training.validation import ValidationProtocol, evaluate_validation_protocol  # noqa: E402

C2 = RACINE / "cybervision_gan" / "configs" / "model_a_calibration_small.yaml"
P2_EXPERIENCES = RACINE.parent / "CyberVision_P2_Final" / "Resultats_Complets_V4" / "experiments"
EMPREINTE_VALIDATION_P2 = "82563aecd418b50a3a3cc3d971132e3fb4a7ef324d05282bfb079d08931ff3be"
REFERENCES = {   # seed : (chemin, SHA-256 attendu, distance publiée par P2)
    42: (P2_EXPERIENCES / "calibration_10k/calibration_c2/checkpoints/latest.pt",
         "652fabe6e4edf3f02bf6bdd5a2d66cb5aeace7e3772c0df007492893dd378a47", 0.10477),
    43: (P2_EXPERIENCES / "final_models/c2_seed_43_10k/checkpoints/latest.pt",
         "60082ca7e5f42eec1395bec8d644070be576673601a2f961f17cfd7bd76b8a5c", 0.11376),
}
SORTIE = RACINE / "cybervision_plausibility" / "resultats" / "v2" / "plan_b_reference_A_C2_notre_protocole.json"
IGNORES = {"num_workers"}   # n'influence pas les résultats


def sha256_fichier(chemin: Path) -> str:
    h = hashlib.sha256()
    with open(chemin, "rb") as f:
        for bloc in iter(lambda: f.read(1 << 20), b""):
            h.update(bloc)
    return h.hexdigest()


def verifier_condition_ordre_seul(contenu_p2: str | None, labels_p2: str | None,
                                  notre_val: Path, variables: list[str], *, sans_condition: bool) -> dict:
    """Compare les empreintes de contenu (indépendantes de l'ordre) de P2 avec les nôtres."""
    from outils.empreinte_donnees import empreintes
    nous = empreintes(notre_val, variables)
    etat = {"contenu_valeurs_nous": nous["contenu_valeurs_triees_par_row_uid"],
            "contenu_labels_nous": nous["contenu_labels_tries_par_row_uid"],
            "contenu_valeurs_p2": contenu_p2, "contenu_labels_p2": labels_p2}
    if contenu_p2 is None or labels_p2 is None:
        if not sans_condition:
            raise SystemExit("Condition « ordre seul » non vérifiable : fournir --contenu-p2 et --labels-p2 "
                             "(outils/empreinte_donnees.py lancé par P2), ou --sans-condition (exploratoire).")
        return {**etat, "condition_ordre_seul": "non vérifiée"}
    identique = (contenu_p2 == etat["contenu_valeurs_nous"] and labels_p2 == etat["contenu_labels_nous"])
    if not identique:
        raise SystemExit("Les données de validation de P2 diffèrent des nôtres par leurs VALEURS ou leurs "
                         "labels, pas seulement par l'ordre : le plan B n'est pas valide.")
    return {**etat, "condition_ordre_seul": "vérifiée"}


def _sans(section: dict, ignores: set[str]) -> dict:
    return {k: v for k, v in section.items() if k not in ignores}


def evaluer_reference(chemin: Path, sha_attendu: str | None, config_ref: dict[str, Any],
                      protocole: ValidationProtocol, penalites: PenalitesPlausibilite,
                      device: str = "cpu") -> dict[str, Any]:
    """Réévalue un `latest.pt` de P2 sur notre protocole ; vérifie SHA, config et budget."""
    sha = sha256_fichier(chemin)
    if sha_attendu is not None and sha != sha_attendu:
        raise ValueError(f"SHA-256 inattendu pour {chemin} : {sha}")
    etat = _read_checkpoint(chemin, "cpu")
    cfg = etat["config"]
    for section, ignores in (("model", set()), ("training", IGNORES), ("validation", set())):
        if _sans(cfg[section], ignores) != _sans(config_ref[section], ignores):
            raise ValueError(f"{chemin} : section {section} différente de la configuration de référence.")
    budget = int(cfg["training"]["critic_updates_budget"])
    if int(etat["critic_updates"]) != budget or \
            int(etat["generator_updates"]) != budget // int(cfg["training"]["n_critic"]):
        raise ValueError(f"{chemin} : budget non atteint ({etat['critic_updates']} C, {etat['generator_updates']} G).")
    generator, _ = build_models(cfg)
    generator.load_state_dict(etat["generator"])
    generator.to(device)
    return {
        "checkpoint": "/".join(chemin.parts[-7:]),  # pas de chemin personnel
        "checkpoint_sha256": sha,
        "seed": int(cfg["project"]["seed"]),
        "critic_updates": int(etat["critic_updates"]),
        "generator_updates": int(etat["generator_updates"]),
        "distance_publiee_p2": float(etat["history"][-1]["val_distribution_distance"]),
        "empreinte_validation_p2": etat["history"][-1].get("validation_protocol_sha256"),
        "val_distribution_distance": evaluate_validation_protocol(generator, protocole, torch.device(device)),
        "validation_protocol_sha256": protocole.metadata["fingerprint_sha256"],
        **penalite_sur_protocole(generator, protocole, penalites, device),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plan B : A-C2 de P2 réévalué avec notre protocole.")
    parser.add_argument("--contenu-p2", help="contenu_valeurs_triees_par_row_uid calculé par P2")
    parser.add_argument("--labels-p2", help="contenu_labels_tries_par_row_uid calculé par P2")
    parser.add_argument("--sans-condition", action="store_true",
                        help="calcul exploratoire sans vérifier la condition « ordre seul »")
    parser.add_argument("--seeds", type=int, nargs="+", default=sorted(REFERENCES))
    parser.add_argument("--sortie", type=Path, default=SORTIE)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)

    config_ref = yaml.safe_load(C2.read_text(encoding="utf-8"))
    protocole = protocole_validation(config_ref)
    variables = json.loads((RACINE / config_ref["paths"]["artifacts_dir"] / "matrix_layout.json")
                           .read_text(encoding="utf-8"))["features"]
    condition = verifier_condition_ordre_seul(
        args.contenu_p2, args.labels_p2,
        RACINE / config_ref["paths"]["processed_dir"] / "val_scaled.parquet", variables,
        sans_condition=args.sans_condition)
    penalites = PenalitesPlausibilite.depuis_fichiers()
    resultats = []
    for seed in args.seeds:
        chemin, sha, publiee = REFERENCES[seed]
        ligne = evaluer_reference(chemin, sha, config_ref, protocole, penalites, args.device)
        if round(ligne["distance_publiee_p2"], 5) != publiee:
            raise ValueError(f"seed {seed} : distance publiée {ligne['distance_publiee_p2']} ≠ {publiee}")
        resultats.append(ligne)
    sortie = {"plan": "B", "condition": condition,
              "protocole": {k: v for k, v in protocole.metadata.items() if k != "class_statistics"},
              "empreinte_validation_p2_attendue": EMPREINTE_VALIDATION_P2,
              "references": resultats}
    args.sortie.parent.mkdir(parents=True, exist_ok=True)
    args.sortie.write_text(json.dumps(sortie, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(sortie, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
