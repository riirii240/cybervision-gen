"""Entraînement des variantes P3 avec la boucle et le runner de P2 (V4).

v2 : P3 ne copie plus la boucle d'entraînement. Il appelle le runner de P2
(`cybervision_gan.experiments.runner.run_experiment`) et ne branche que deux points
d'extension :
  - `generator_loss_extra_factory` : perte G += λ_plaus × pénalité de plausibilité ;
  - `critic_factory`              : critique à projection si `model.critique: projection`.
Tout le reste vient de P2 sans modification : budget fixe (critic_updates_budget),
validation déterministe (empreinte SHA-256), instrumentation, checkpoints, reprise.
Avec λ = 0 et le critique de P2, le run est bit à bit le modèle A de P2.

Les configurations P3 (`cybervision_plausibility/configs/*.yaml`) héritent d'une
configuration P2 (clé `herite_de`, ici la config commune C2) et ne changent que :
`project.name`, `plausibilite.lambda`, `model.critique`. Le test n'est jamais chargé.

Exemples (depuis la racine de la repo) :
    python cybervision_plausibility/entrainement.py --config cybervision_plausibility/configs/B_c2.yaml --smoke
    python cybervision_plausibility/entrainement.py --config cybervision_plausibility/configs/B_c2.yaml --lambda 0.03
    python cybervision_plausibility/entrainement.py --config cybervision_plausibility/configs/C_proj_c2.yaml --seed 43

La boucle copiée de la v1 (modèles A/B/C du rapport v1, 100 époques) reste dans
l'historique Git (commit e16d089) ; ses résultats sont dans `resultats/`.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import json
import platform
import sys
import tempfile
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

DOSSIER = Path(__file__).resolve().parent
RACINE = DOSSIER.parent
for chemin in (RACINE, RACINE / "cybervision_data", DOSSIER):
    if str(chemin) not in sys.path:
        sys.path.insert(0, str(chemin))

# Code de la Personne 2 (réutilisé tel quel)
import cybervision_gan.experiments.runner as runner_p2  # noqa: E402
from cybervision_gan.experiments.runner import build_models, run_experiment  # noqa: E402
from cybervision_gan.training.train import load_checkpoint  # noqa: E402
from cybervision_gan.training.validation import (  # noqa: E402
    ValidationProtocol, build_validation_protocol, evaluate_validation_protocol,
)
from contraintes import ARTEFACTS, CONTRAINTES  # noqa: E402
from classifieur_auxiliaire import fabrique_perte_classification  # noqa: E402
from critique_projection import CritiqueProjection  # noqa: E402  (modèle C)
from penalites import PenalitesPlausibilite  # noqa: E402
from reconstruction import avec_reconstruction  # noqa: E402

CONFIGS = DOSSIER / "configs"
RUNS = DOSSIER / "sorties" / "runs"          # jamais dans Git (sorties/ est ignoré)
CLES_P3 = ("plausibilite", "classification_auxiliaire", "reconstruction")                   # sections propres à P3 (ignorées par P2)
# Empreinte du protocole de validation de P2, obtenue avec NOS données P1 sur Linux (Colab, torch 2.14.1 / numpy 2.4.6 ; WSL : même valeur).
EMPREINTE_P2 = "82563aecd418b50a3a3cc3d971132e3fb4a7ef324d05282bfb079d08931ff3be"
# Même protocole, mêmes données, sous Windows : seule la valeur du bruit latent diffère (torch.randn, 1 à 2 ULP sur ~1 % des valeurs,
# MSVC ≠ GCC) ; voir docs/journal_P3.md (« Cause exacte de l'écart d'empreinte ») et outils/diagnostic_empreinte.py.
EMPREINTE_WINDOWS = "91d9107be13190985efeafb06376cfeb49bb2b1ad07a37f984a58bd403db1028"


def empreinte_attendue(systeme: str | None = None) -> str:
    """Empreinte attendue sur la plateforme d'exécution : Linux (entraînement) = celle de P2 ; Windows = contrôle local.
    Toutes les empreintes d'un même pipeline doivent être égales entre elles ET à cette valeur ; une plateforme non qualifiée
    est une erreur technique (le bruit latent n'y est pas garanti identique)."""
    systeme = systeme or platform.system()
    if systeme == "Linux":
        return EMPREINTE_P2
    if systeme == "Windows":
        return EMPREINTE_WINDOWS
    raise RuntimeError(f"Plateforme {systeme!r} non qualifiée pour l'empreinte de validation (Linux ou Windows attendus).")


EMPREINTE_REFERENCE = empreinte_attendue()           # valeur attendue sur CETTE plateforme


# ----------------------------------------------------------------------------
# Configuration : héritage d'une config P2
# ----------------------------------------------------------------------------
def _fusion(base: dict, ajout: dict) -> dict:
    """Fusion récursive : les valeurs de `ajout` remplacent celles de `base`."""
    sortie = copy.deepcopy(base)
    for cle, valeur in ajout.items():
        if isinstance(valeur, dict) and isinstance(sortie.get(cle), dict):
            sortie[cle] = _fusion(sortie[cle], valeur)
        else:
            sortie[cle] = copy.deepcopy(valeur)
    return sortie


def charger_config(chemin: str | Path, *, lambda_plaus: float | None = None,
                   surcharges: dict[str, Any] | None = None) -> dict[str, Any]:
    """Config P3 effective = config P2 héritée (`herite_de`, relatif à la racine) + surcharges P3."""
    p3 = yaml.safe_load(Path(chemin).read_text(encoding="utf-8")) or {}
    parent = p3.pop("herite_de", None)
    if parent is None:
        raise ValueError(f"{chemin} : clé 'herite_de' absente (config P2 de référence).")
    base = yaml.safe_load((RACINE / parent).read_text(encoding="utf-8"))
    interdites = {"training", "validation", "paths"} & set(p3)
    if interdites:
        raise ValueError(f"{chemin} : une config P3 ne doit pas changer {sorted(interdites)} "
                         "(même budget, même validation, mêmes données que la référence P2).")
    config = _fusion(base, p3)
    if surcharges:                       # valeurs calculées par le code (ex. λ_plaus retenu à la tâche 3)
        if {"training", "validation"} & set(surcharges):
            raise ValueError("Les surcharges ne doivent pas changer training/validation/paths.")
        if set(surcharges.get("paths", {})) - {"processed_dir"}:      # seule exception : le dossier du train (régime réduit)
            raise ValueError("Les surcharges ne doivent pas changer training/validation/paths.")
        config = _fusion(config, surcharges)
    config.setdefault("plausibilite", {}).setdefault("lambda", 0.0)
    if lambda_plaus is not None:
        config["plausibilite"]["lambda"] = float(lambda_plaus)
    if float(config["plausibilite"]["lambda"]) < 0:
        raise ValueError("plausibilite.lambda doit être positif ou nul.")
    if float((config.get("classification_auxiliaire") or {}).get("lambda", 0.0)) < 0:
        raise ValueError("classification_auxiliaire.lambda doit être positif ou nul.")
    if not isinstance(config.get("reconstruction", {}) or {}, dict):
        raise ValueError("reconstruction doit être un dictionnaire (ex. {actif: true}).")
    critique = config["model"].get("critique", "concat")
    if critique not in ("concat", "projection"):
        raise ValueError(f"model.critique inconnu : {critique!r}")
    chemin = Path(chemin).resolve()
    config["p3"] = {"herite_de": parent,
                    "config_p3": chemin.relative_to(RACINE).as_posix() if chemin.is_relative_to(RACINE) else str(chemin)}
    return config


# ----------------------------------------------------------------------------
# Points d'extension branchés sur le runner de P2
# ----------------------------------------------------------------------------
def fabrique_critique(config: dict[str, Any]) -> torch.nn.Module:
    """Critique à projection (modèle C), mêmes couches cachées que la référence P2."""
    m = config["model"]
    return CritiqueProjection(m["n_classes"], m["n_features"], m["critic_hidden_dims"])


def _ascii(texte: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", texte) if not unicodedata.combining(c))


def fabrique_perte_plausibilite(config: dict[str, Any], *, contraintes: Path = CONTRAINTES):
    """Terme G = λ × pénalité ; None si λ = 0 (le run est alors exactement A)."""
    lam = float(config.get("plausibilite", {}).get("lambda", 0.0))
    if lam == 0.0:
        return None
    penalites = PenalitesPlausibilite.depuis_fichiers(contraintes)

    def terme(generated: torch.Tensor, labels: torch.Tensor):
        if penalites.vmin.device != generated.device:
            penalites.to(generated.device)
        total, familles = penalites(generated)
        details = {"penalite_plausibilite": float(total.detach())}
        details.update({f"penalite_{_ascii(f)}": float(v.detach()) for f, v in familles.items()})
        return lam * total, details

    return terme


def fabrique_pertes_g(config: dict[str, Any]):
    """Termes G de P3 : λ_plaus × pénalité + λ_cls × CE du classifieur gelé (somme ; None si les deux sont nuls)."""
    termes = [t for t in (fabrique_perte_plausibilite(config), fabrique_perte_classification(config))
              if t is not None]
    if not termes:
        return None
    if len(termes) == 1:
        return termes[0]

    def somme(generated: torch.Tensor, labels: torch.Tensor):
        total, details = 0.0, {}
        for terme in termes:
            valeur, d = terme(generated, labels)
            total = total + valeur
            details.update(d)
        return total, details

    return somme


def options_runner(config: dict[str, Any]) -> dict[str, Any]:
    """Arguments à passer à run_experiment ; aucun pour A (critique et perte de P2)."""
    projection = config["model"].get("critique", "concat") == "projection"
    return {
        "critic_factory": fabrique_critique if projection else None,
        "generator_loss_extra_factory": fabrique_pertes_g,
    }


def reconstruction_active(config: dict[str, Any]) -> bool:
    return bool((config.get("reconstruction") or {}).get("actif", False))


def construire_modeles(config: dict[str, Any]):
    """Générateur + critique d'une config P3 (v2) ou d'un checkpoint v1.

    Avec `reconstruction.actif: true` (variante B_recon, tâche 7), le générateur est suivi de la couche
    de reconstruction (sans paramètre : les checkpoints restent au format de P2).
    """
    generateur, critique = build_models(config, critic_factory=options_runner(config)["critic_factory"])
    if reconstruction_active(config):
        generateur = avec_reconstruction(generateur)
    return generateur, critique


@contextlib.contextmanager
def _modeles_p3(config: dict[str, Any]):
    """Fait construire au runner de P2 le générateur de la variante, SANS modifier le code de P2.

    Le runner appelle `build_models` de son propre module ; on le remplace le temps du run (B_recon
    seulement). Pour toute autre variante, rien n'est remplacé : le run reste celui de P2.
    """
    if not reconstruction_active(config):
        yield
        return
    original = runner_p2.build_models

    def construire(cfg, critic_factory=None):
        generateur, critique = original(cfg, critic_factory=critic_factory)
        return avec_reconstruction(generateur), critique

    runner_p2.build_models = construire
    try:
        yield
    finally:
        runner_p2.build_models = original


# ----------------------------------------------------------------------------
# Mesure de la pénalité sur le protocole de validation de P2 (information)
# ----------------------------------------------------------------------------
def protocole_validation(config: dict[str, Any]) -> ValidationProtocol:
    """Reconstruit le protocole de validation de P2 (mêmes lignes, labels, bruits)."""
    artefacts = RACINE / config["paths"]["artifacts_dir"]
    variables = json.loads((artefacts / "matrix_layout.json").read_text(encoding="utf-8"))["features"]
    labels = json.loads((artefacts / "label_encoding.json").read_text(encoding="utf-8"))
    val = pd.read_parquet(RACINE / config["paths"]["processed_dir"] / "val_scaled.parquet",
                          columns=variables + ["label"])
    v = config["validation"]
    return build_validation_protocol(
        val[variables].to_numpy(np.float32), val["label"].map(labels).to_numpy(np.int64),
        latent_dim=int(config["model"]["latent_dim"]), seed=int(v["seed"]),
        samples_per_class=int(v["samples_per_class"]), batch_size=int(v["batch_size"]),
        interval_critic_updates=v.get("interval_critic_updates"),
    )


@torch.no_grad()
def penalite_sur_protocole(generator, protocole: ValidationProtocol, penalites: PenalitesPlausibilite,
                           device: str | torch.device = "cpu") -> dict[str, float]:
    """Pénalité moyenne des exemples générés avec les bruits et labels figés de la validation."""
    etait_en_train = generator.training
    generator.eval()
    penalites = penalites.to(device)
    faux = torch.cat([
        generator(protocole.latent[i:i + protocole.batch_size].to(device),
                  protocole.labels[i:i + protocole.batch_size].to(device))
        for i in range(0, len(protocole.labels), protocole.batch_size)
    ])
    generator.train(etait_en_train)
    total, familles = penalites(faux)
    return {"penalite_plausibilite": float(total),
            **{f"penalite_{_ascii(f)}": float(v) for f, v in familles.items()}}


def bilan_validation(run_dir: Path, config: dict[str, Any], *, protocole: ValidationProtocol | None = None,
                     device: str = "cpu") -> dict[str, Any]:
    """Écrit `p3_validation.json` pour latest.pt (point retenu par P2 au budget final).

    Contient : empreinte du protocole (doit valoir EMPREINTE_REFERENCE pour tous les runs P3 et le
    A réentraîné), distance de validation de P2 et pénalité de plausibilité sur la validation.
    Fonctionne aussi pour un run A lancé par le runner de P2 (config sans section P3).
    """
    protocole = protocole or protocole_validation(config)
    enregistre = json.loads((run_dir / "validation_protocol.json").read_text(encoding="utf-8"))
    if enregistre["fingerprint_sha256"] != protocole.metadata["fingerprint_sha256"]:
        raise RuntimeError("Empreinte du protocole de validation différente de celle du run.")
    generator, _ = construire_modeles(config)
    etat = load_checkpoint(run_dir / "checkpoints" / "latest.pt", generator, map_location=device)
    generator.to(device)
    bilan = {
        "checkpoint": "latest.pt",
        "critic_updates": int(etat["critic_updates"]),
        "generator_updates": int(etat["generator_updates"]),
        "seed": int(config["project"]["seed"]),
        "validation_protocol_sha256": protocole.metadata["fingerprint_sha256"],
        "empreinte_reference": protocole.metadata["fingerprint_sha256"] == EMPREINTE_REFERENCE,
        "plateforme": platform.platform(),
        "val_distribution_distance": evaluate_validation_protocol(generator, protocole, torch.device(device)),
        "plausibilite_lambda": float(config.get("plausibilite", {}).get("lambda", 0.0)),
        "critique": config["model"].get("critique", "concat"),
        **penalite_sur_protocole(generator, protocole, PenalitesPlausibilite.depuis_fichiers(), device),
    }
    (run_dir / "p3_validation.json").write_text(json.dumps(bilan, indent=2, ensure_ascii=False),
                                                 encoding="utf-8")
    return bilan


def courbes_p3(run_dir: Path) -> Path | None:
    """`figures/p3_penalite.png` : pénalité totale et par famille, par update critique (runs avec λ > 0)."""
    lignes = json.loads((run_dir / "checkpoints" / "training_metrics.json").read_text(encoding="utf-8"))
    lignes = [r for r in lignes if r.get("penalite_plausibilite") is not None]
    if not lignes:
        return None
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = [r["critic_updates"] for r in lignes]
    figure, (gauche, droite) = plt.subplots(1, 2, figsize=(11, 4))
    gauche.plot(x, [r["penalite_plausibilite"] for r in lignes], marker="o")
    gauche.set_title("penalite_plausibilite (moyenne par update G)")
    for cle in sorted(k for k in lignes[0] if k.startswith("penalite_") and k != "penalite_plausibilite"):
        droite.plot(x, [r[cle] for r in lignes], marker=".", label=cle.removeprefix("penalite_"))
    droite.set_yscale("symlog", linthresh=1e-3)
    droite.set_title("pénalité par famille")
    droite.legend(fontsize=8)
    for axe in (gauche, droite):
        axe.set_xlabel("Updates critique")
        axe.grid(alpha=0.3)
    figure.tight_layout()
    sortie = run_dir / "figures" / "p3_penalite.png"
    sortie.parent.mkdir(exist_ok=True)
    figure.savefig(sortie, dpi=160)
    plt.close(figure)
    return sortie


# ----------------------------------------------------------------------------
def lancer(config_p3: str | Path | None = None, *, lambda_plaus: float | None = None,
           surcharges: dict[str, Any] | None = None,
           run_root: str | Path = RUNS, run_name: str | None = None, resume_run: str | Path | None = None,
           seed: int | None = None, critic_updates: int | None = None, device: str | None = None,
           dry_run: bool = False) -> Path:
    """Lance (ou reprend) un run P3 avec le runner de P2, puis écrit p3_validation.json."""
    run_root = Path(run_root)
    config_path = None
    if resume_run is not None:
        if config_p3 is not None or lambda_plaus is not None:
            raise ValueError("Une reprise utilise la config_effective.yaml du run : ne pas passer --config/--lambda.")
        effective = yaml.safe_load((Path(resume_run) / "config_effective.yaml").read_text(encoding="utf-8"))
    else:
        effective = charger_config(config_p3, lambda_plaus=lambda_plaus, surcharges=surcharges)
        run_root.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", dir=run_root, delete=False,
                                         encoding="utf-8") as f:
            yaml.safe_dump(effective, f, sort_keys=False, allow_unicode=True)
            config_path = Path(f.name)
    try:
        with _modeles_p3(effective):
            run_dir = run_experiment(
                config_path, run_root=run_root, run_name=run_name, resume_run=resume_run, seed=seed,
                critic_updates=critic_updates, device=device, dry_run=dry_run, **options_runner(effective),
            )
    finally:
        if config_path is not None:
            config_path.unlink(missing_ok=True)
    if not dry_run:
        config_run = yaml.safe_load((run_dir / "config_effective.yaml").read_text(encoding="utf-8"))
        bilan_validation(run_dir, config_run)
        courbes_p3(run_dir)
    return run_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Entraîne une variante P3 avec le runner de P2.")
    parser.add_argument("--config", type=Path, help="config P3 (cybervision_plausibility/configs/*.yaml)")
    parser.add_argument("--lambda", dest="lam", type=float, help="surcharge de plausibilite.lambda")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--critic-updates", type=int, help="surcharge du budget (essais seulement)")
    parser.add_argument("--smoke", action="store_true", help="test rapide : 5 updates critique")
    parser.add_argument("--run-root", type=Path, default=RUNS)
    parser.add_argument("--run-name")
    parser.add_argument("--resume-run", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--bilan-run", type=Path,
                        help="écrit seulement p3_validation.json pour un run existant (ex. A lancé par le runner P2)")
    args = parser.parse_args(argv)
    if args.bilan_run is not None:
        config_run = yaml.safe_load((args.bilan_run / "config_effective.yaml").read_text(encoding="utf-8"))
        print(json.dumps(bilan_validation(args.bilan_run, config_run), indent=2, ensure_ascii=False))
        return 0
    if args.resume_run is None and args.config is None:
        parser.error("--config est obligatoire (sauf avec --resume-run).")
    budget = 5 if args.smoke else args.critic_updates
    run_dir = lancer(args.config, lambda_plaus=args.lam, run_root=args.run_root, run_name=args.run_name,
                     resume_run=args.resume_run, seed=args.seed, critic_updates=budget,
                     device=args.device, dry_run=args.dry_run)
    print(f"Run : {run_dir}")
    if (run_dir / "p3_validation.json").is_file():
        print((run_dir / "p3_validation.json").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
