"""Génère les ratios P2 depuis un checkpoint explicitement sélectionné."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import numpy as np
import torch

from cybervision_gan.evaluation.export import (
    DEFAULT_RARE_CLASSES,
    DEFAULT_RATIOS,
    generate_and_export_ratios,
)
from cybervision_gan.experiments.runner import PROJECT_ROOT, build_models, load_yaml
from cybervision_gan.training.train import load_checkpoint


def _project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def validate_checkpoint_for_export(
    state: dict, config: dict,
) -> tuple[int, float]:
    """Vérifie que le checkpoint représente le budget final sélectionné."""
    checkpoint_config = state.get("config", {})
    for section in ("model", "training", "validation"):
        if checkpoint_config.get(section) != config.get(section):
            raise ValueError(
                f"Le checkpoint et la configuration diffèrent pour la section {section}."
            )
    checkpoint_seed = checkpoint_config.get("project", {}).get("seed")
    if checkpoint_seed != config.get("project", {}).get("seed"):
        raise ValueError("Le checkpoint et la configuration n'utilisent pas la même seed.")
    budget = config.get("training", {}).get("critic_updates_budget")
    checkpoint_updates = int(state.get("critic_updates", state.get("global_step", -1)))
    if budget is None or checkpoint_updates != int(budget):
        raise ValueError(
            "L'export scientifique exige un checkpoint au budget critique final."
        )
    final_rows = [
        row for row in state.get("history", [])
        if row.get("critic_updates") == checkpoint_updates
        and row.get("val_distribution_distance") is not None
        and np.isfinite(float(row["val_distribution_distance"]))
    ]
    if not final_rows:
        raise ValueError(
            "Le checkpoint ne contient pas la distance de validation au budget final."
        )
    return checkpoint_updates, float(final_rows[-1]["val_distribution_distance"])


def run_generation(args: argparse.Namespace) -> list[Path]:
    config = load_yaml(args.config)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA demandé mais indisponible.")
    generator, _ = build_models(config)
    state = load_checkpoint(args.checkpoint, generator, map_location=device)
    checkpoint_updates, final_validation_distance = validate_checkpoint_for_export(
        state, config,
    )
    generator.to(device).eval()

    processed_dir = _project_path(config["paths"]["processed_dir"])
    artifacts_dir = _project_path(config["paths"]["artifacts_dir"])
    train_path = processed_dir / "train_scaled.parquet"
    train_labels = pd.read_parquet(train_path, columns=["label"])["label"].tolist()
    layout = json.loads((artifacts_dir / "matrix_layout.json").read_text(encoding="utf-8"))
    label_to_index = json.loads(
        (artifacts_dir / "label_encoding.json").read_text(encoding="utf-8")
    )
    feature_schema = json.loads(
        (artifacts_dir / "feature_schema.json").read_text(encoding="utf-8")
    )

    data_package = PROJECT_ROOT / "cybervision_data"
    if str(data_package) not in sys.path:
        sys.path.insert(0, str(data_package))
    from cvgen_data.scaling import FlowScaler

    scaler = FlowScaler.from_json(str(artifacts_dir / "scaler.json"))
    return generate_and_export_ratios(
        generator=generator,
        train_labels=train_labels,
        ratios=args.ratios,
        rare_classes=args.rare_classes,
        features=layout["features"],
        label_to_index=label_to_index,
        scaler=scaler,
        feature_schema=feature_schema,
        checkpoint_path=args.checkpoint,
        config=config,
        training_seed=int(config["project"]["seed"]),
        generation_seed=args.generation_seed,
        output_root=args.output_root,
        latent_dim=int(config["model"]["latent_dim"]),
        device=device,
        batch_size=args.batch_size,
        checkpoint_critic_updates=checkpoint_updates,
        checkpoint_validation_distance=final_validation_distance,
        checkpoint_selection_rule="configuration selected by final validation distance; checkpoint at final budget",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--ratios", nargs="+", type=float, default=list(DEFAULT_RATIOS))
    parser.add_argument(
        "--rare-classes", nargs="+", default=list(DEFAULT_RARE_CLASSES),
    )
    parser.add_argument("--generation-seed", type=int, default=4242)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    return parser


def main(argv: list[str] | None = None) -> int:
    outputs = run_generation(build_parser().parse_args(argv))
    for path in outputs:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
