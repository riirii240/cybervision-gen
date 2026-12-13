"""Tâche 11 — Exports pour la Personne 4, au contrat de la Personne 2.

Contrat repris tel quel : `cybervision_gan.evaluation.export.generate_and_export_ratios` (fonction de P2, NON modifiée) :
seed × ratio (0,5 / 1 / 2) × {synthetic_scaled, synthetic_raw, synthetic_postprocessed}.parquet + provenance.json,
classes Bot, PortScan, DoS Slowhttptest, effectif = floor(ratio × effectif_train + 0,5), seed de génération 4242
(graine de classe = 4242 + indice de classe), 63 variables dans l'ordre de matrix_layout.json + label + label_index.

Seule différence avec P2, déclarée dans provenance.json : `synthetic_postprocessed` = inverse du scaler + arrondi P1
+ RÉPARATION P3 (`reparation.reparer`, règles imposées uniquement), au lieu du seul arrondi P1. `synthetic_scaled` et
`synthetic_raw` sont strictement ceux de P2 (sortie brute du générateur, avant toute réparation).

Modèle exporté : B_recon (variante retenue, `variante_retenue.json`), checkpoints `latest.pt` des seeds 42 et 43.
Lecture seule sur le train (effectifs) ; le split test n'est jamais lu.

Régime réduit (`--regime-reduit`) : A et B_recon entraînés sur les fractions 1 / 5 / 10 % (seed 42), même contrat, mais
effectifs calculés sur le train RÉDUIT de la même fraction (SHA-256 vérifié contre `regime_reduit/verification_fractions.json`).
`synthetic_postprocessed` : réparation P3 pour B_recon ; post-traitement de P2 inchangé (arrondi P1) pour A.
Sortie : `<sortie>/<modele>_frac<x>/seed_42/ratio_*` (ex. `A_frac0.01`, `B_recon_frac0.1`), même organisation
que la livraison principale.

    python exports_p4.py --sortie ../../Livraison_P4_P3
    python exports_p4.py --regime-reduit --sortie ../../Livraison_P4_P3/reduit
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import sys
import tempfile
from pathlib import Path

import pandas as pd
import torch
import yaml

DOSSIER = Path(__file__).resolve().parent
sys.path.insert(0, str(DOSSIER))
sys.path.insert(0, str(DOSSIER.parent / "cybervision_data"))
sys.path.insert(0, str(DOSSIER.parent))

import chemins  # noqa: E402
from cvgen_data.scaling import FlowScaler  # noqa: E402
from cybervision_gan.evaluation.export import (DEFAULT_RARE_CLASSES, DEFAULT_RATIOS, generate_and_export_ratios,  # noqa: E402
                                                sha256_file)
from cybervision_gan.experiments.generate_ratios import validate_checkpoint_for_export  # noqa: E402
from cybervision_gan.training.train import load_checkpoint  # noqa: E402
from entrainement import ARTEFACTS, construire_modeles  # noqa: E402
from reparation import effort_reparation, reparer  # noqa: E402

DONNEES = DOSSIER.parent / "cybervision_data" / "data" / "processed"
SEEDS = (42, 43)
SEED_GENERATION = 4242
EFFECTIFS_SAFIA = {0.5: 3089, 1.0: 6176, 2.0: 12352}     # export_validation.csv de P2 (total des 3 classes)


def _slug(ratio: float) -> str:
    return f"ratio_{float(ratio):g}".replace(".", "p")


def exporter(sortie: Path, run_root: Path, variante: str = "B_recon_c2", seeds=SEEDS, ratios=DEFAULT_RATIOS) -> list[Path]:
    schema = json.loads((ARTEFACTS / "feature_schema.json").read_text(encoding="utf-8"))
    layout = json.loads((ARTEFACTS / "matrix_layout.json").read_text(encoding="utf-8"))
    labels = json.loads((ARTEFACTS / "label_encoding.json").read_text(encoding="utf-8"))
    variables = layout["features"]
    scaler = FlowScaler.from_json(str(ARTEFACTS / "scaler.json"))
    train_labels = pd.read_parquet(DONNEES / "train_scaled.parquet", columns=["label"])["label"].tolist()
    sortie.mkdir(parents=True, exist_ok=True)
    produits: list[Path] = []
    for seed in seeds:
        run = run_root / f"{variante}_seed{seed}"
        config = yaml.safe_load((run / "config_effective.yaml").read_text(encoding="utf-8"))
        generateur, _ = construire_modeles(config)
        etat = load_checkpoint(run / "checkpoints" / "latest.pt", generateur, map_location="cpu")
        mises_a_jour, distance = validate_checkpoint_for_export(etat, config)
        generateur.eval()
        dossiers = generate_and_export_ratios(
            generator=generateur, train_labels=train_labels, ratios=list(ratios), rare_classes=list(DEFAULT_RARE_CLASSES),
            features=variables, label_to_index=labels, scaler=scaler, feature_schema=schema,
            checkpoint_path=run / "checkpoints" / "latest.pt", config=config, training_seed=int(config["project"]["seed"]),
            generation_seed=SEED_GENERATION, output_root=sortie, latent_dim=int(config["model"]["latent_dim"]),
            device="cpu", checkpoint_critic_updates=mises_a_jour, checkpoint_validation_distance=distance,
            checkpoint_selection_rule="variante retenue par la règle de la tâche 9 (variante_retenue.json); checkpoint au budget final",
        )
        for dossier in dossiers:
            _reparer_et_completer(dossier, run, variables, scaler, schema)
            produits.append(dossier)
    return produits


def _reparer_et_completer(dossier: Path, run: Path, variables, scaler, schema) -> None:
    """synthetic_postprocessed = arrondi P1 + réparation P3 (mêmes observations que scaled / raw) ; provenance complétée."""
    scaled = pd.read_parquet(dossier / "synthetic_scaled.parquet")
    post_p2 = scaler.inverse_transform(scaled[variables], postprocess=True, schema=schema)
    repare = reparer(post_p2[variables], schema)[variables].copy()
    repare["label"] = scaled["label"].to_numpy()
    repare["label_index"] = scaled["label_index"].to_numpy()
    repare.to_parquet(dossier / "synthetic_postprocessed.parquet", index=False)
    effort = effort_reparation(post_p2[variables], repare[variables], variables)

    prov_chemin = dossier / "provenance.json"
    prov = json.loads(prov_chemin.read_text(encoding="utf-8"))
    prov["postprocessed_definition"] = ("inverse du scaler + arrondi P1 + réparation P3 (reparation.reparer, règles imposées "
                                        "uniquement). Contrairement à P2 (arrondi seul).")
    prov["scaled_and_raw_definition"] = "identiques au contrat P2 : sortie brute du générateur, avant toute réparation"
    prov["p3"] = {"modele": "B_recon", "run": run.name, "variante_retenue_sha256": sha256_file(
                      chemins.RESULTATS_V2 / "variante_retenue.json"),
                  "effort_reparation": {k: (float(v) if not isinstance(v, (dict, list)) else v) for k, v in effort.items()},
                  "plateforme_generation": f"{platform.system()} {platform.release()}, torch {torch.__version__}, CPU",
                  "remarque": ("le bruit latent torch.randn diffère de ~1-2 ULP entre Windows et Linux : à seed égale, les "
                               "valeurs diffèrent d'environ 1e-7 relatif entre plateformes (journal_P3.md)")}
    prov["sha256"] = {nom: sha256_file(dossier / nom) for nom in
                      ("synthetic_scaled.parquet", "synthetic_raw.parquet", "synthetic_postprocessed.parquet")}
    prov_chemin.write_text(json.dumps(prov, indent=2, ensure_ascii=False), encoding="utf-8")


FRACTIONS = ("0p01", "0p05", "0p1")
MODELES_REDUITS = {"A": "A_c2", "B_recon": "B_recon_c2"}
SEED_REDUIT = 42


def dossier_reduit(modele: str, fraction: str) -> str:
    """Nom de dossier demandé par P4 : A_frac0.01, B_recon_frac0.1, ... (fraction "0p01" -> "0.01")."""
    return f"{modele}_frac{fraction.replace('p', '.')}"


def _sha256(chemin: Path) -> str:
    h = hashlib.sha256()
    with open(chemin, "rb") as f:
        for bloc in iter(lambda: f.read(1 << 20), b""):
            h.update(bloc)
    return h.hexdigest()


def train_reduit(fraction: str) -> Path:
    """train_scaled de la fraction, SHA-256 vérifié contre la vérification des fractions (sinon arrêt)."""
    chemin = DONNEES / "reduced" / f"frac{fraction}" / "train_scaled.parquet"
    attendu = json.loads((chemin_resultats() / "regime_reduit" / "verification_fractions.json")
                         .read_text(encoding="utf-8"))[f"frac{fraction}"]["sha256_train_scaled_reduit"]
    if _sha256(chemin) != attendu:
        raise ValueError(f"{chemin} : SHA-256 différent de verification_fractions.json")
    return chemin


def chemin_resultats() -> Path:
    return chemins.RESULTATS_V2


def exporter_regime_reduit(sortie: Path, run_root: Path, fractions=FRACTIONS, ratios=DEFAULT_RATIOS) -> list[Path]:
    """Exports des runs du régime réduit : <sortie>/<modele>_frac<x>/seed_42/ratio_*."""
    schema = json.loads((ARTEFACTS / "feature_schema.json").read_text(encoding="utf-8"))
    layout = json.loads((ARTEFACTS / "matrix_layout.json").read_text(encoding="utf-8"))
    labels = json.loads((ARTEFACTS / "label_encoding.json").read_text(encoding="utf-8"))
    variables = layout["features"]
    scaler = FlowScaler.from_json(str(ARTEFACTS / "scaler.json"))
    produits: list[Path] = []
    for modele, prefixe in MODELES_REDUITS.items():
        for fraction in fractions:
            cible = sortie / dossier_reduit(modele, fraction) / f"seed_{SEED_REDUIT}"
            if cible.exists():
                raise FileExistsError(f"Refus d'écraser des exports existants : {cible}")
            chemin_train = train_reduit(fraction)
            train_labels = pd.read_parquet(chemin_train, columns=["label"])["label"].tolist()
            run = run_root / f"{prefixe}_frac{fraction}_seed{SEED_REDUIT}"
            config = yaml.safe_load((run / "config_effective.yaml").read_text(encoding="utf-8"))
            if not str(config["paths"]["processed_dir"]).replace("\\", "/").endswith(f"reduced/frac{fraction}"):
                raise ValueError(f"{run.name} : processed_dir ne correspond pas à la fraction {fraction}")
            generateur, _ = construire_modeles(config)
            etat = load_checkpoint(run / "checkpoints" / "latest.pt", generateur, map_location="cpu")
            mises_a_jour, distance = validate_checkpoint_for_export(etat, config)
            generateur.eval()
            with tempfile.TemporaryDirectory(dir=sortie.parent if sortie.parent.exists() else None) as tmp:
                dossiers = generate_and_export_ratios(
                    generator=generateur, train_labels=train_labels, ratios=list(ratios),
                    rare_classes=list(DEFAULT_RARE_CLASSES), features=variables, label_to_index=labels, scaler=scaler,
                    feature_schema=schema, checkpoint_path=run / "checkpoints" / "latest.pt", config=config,
                    training_seed=int(config["project"]["seed"]), generation_seed=SEED_GENERATION, output_root=Path(tmp),
                    latent_dim=int(config["model"]["latent_dim"]), device="cpu", checkpoint_critic_updates=mises_a_jour,
                    checkpoint_validation_distance=distance,
                    checkpoint_selection_rule=f"régime réduit frac{fraction} : checkpoint au budget final (latest.pt)",
                )
                cible.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(dossiers[0].parent), str(cible))       # <tmp>/<config>/seed_42 -> cible
            for ratio in ratios:
                dossier = cible / _slug(ratio)
                if modele == "B_recon":
                    _reparer_et_completer(dossier, run, variables, scaler, schema)
                prov_chemin = dossier / "provenance.json"
                prov = json.loads(prov_chemin.read_text(encoding="utf-8"))
                prov["checkpoint"] = f"sorties/runs/v2/{run.name}/checkpoints/latest.pt"   # chemin relatif (aucun chemin personnel)
                if modele == "A":
                    prov["postprocessed_definition"] = "post-traitement de P2 inchangé : inverse du scaler + arrondi P1 (sans réparation P3)"
                    prov["sha256"] = {nom: sha256_file(dossier / nom) for nom in
                                      ("synthetic_scaled.parquet", "synthetic_raw.parquet", "synthetic_postprocessed.parquet")}
                    prov["p3"] = {"modele": "A", "run": run.name,
                                  "plateforme_generation": f"{platform.system()} {platform.release()}, torch {torch.__version__}, CPU"}
                prov["p3"]["regime_reduit"] = {"fraction": fraction, "train_reduit_sha256": _sha256(chemin_train),
                                               "effectifs_calcules_sur": f"reduced/frac{fraction}/train_scaled.parquet"}
                prov_chemin.write_text(json.dumps(prov, indent=2, ensure_ascii=False), encoding="utf-8")
                produits.append(dossier)
    return produits


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sortie", type=Path, required=True)
    p.add_argument("--runs", type=Path, default=chemins.RUNS_V2)
    p.add_argument("--regime-reduit", action="store_true", help="exports des runs du régime réduit (A et B_recon, 3 fractions)")
    args = p.parse_args(argv)
    fonction = exporter_regime_reduit if args.regime_reduit else exporter
    for d in fonction(args.sortie, args.runs):
        print(d)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
