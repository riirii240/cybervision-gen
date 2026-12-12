"""Runner YAML du WGAN-GP A, sans exécution automatique à l'import."""
from __future__ import annotations

import argparse
import copy
import json
import traceback
import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

from cybervision_gan.models import Critic, Generator
from cybervision_gan.training.instrumentation import (
    count_trainable_parameters,
    runtime_environment,
)
from cybervision_gan.training.train import (
    GeneratorLossExtra,
    create_dataloader,
    set_seed,
    train_wgan_gp,
)
from cybervision_gan.training.validation import (
    build_validation_protocol,
    save_validation_protocol,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "cybervision_gan" / "configs" / "model_a.yaml"
DEFAULT_RUN_ROOT = PROJECT_ROOT / "cybervision_gan" / "outputs" / "model_a" / "runs"


def load_yaml(path: str | Path) -> dict[str, Any]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Configuration YAML invalide : {path}")
    return data


def validate_config(config: dict[str, Any]) -> None:
    for section in ("project", "paths", "model", "training"):
        if section not in config or not isinstance(config[section], dict):
            raise ValueError(f"Section de configuration absente ou invalide : {section}")
    model = config["model"]
    training = config["training"]
    for key in ("latent_dim", "n_classes", "n_features", "embedding_dim"):
        if int(model[key]) <= 0:
            raise ValueError(f"model.{key} doit être strictement positif.")
    if int(training["batch_size"]) <= 0 or int(training["n_critic"]) <= 0:
        raise ValueError("batch_size et n_critic doivent être strictement positifs.")
    budget = training.get("critic_updates_budget")
    if budget is not None and int(budget) <= 0:
        raise ValueError("critic_updates_budget doit être positif ou null.")
    checkpoint_interval = training.get("checkpoint_interval_updates")
    if checkpoint_interval is not None and int(checkpoint_interval) <= 0:
        raise ValueError("checkpoint_interval_updates doit être positif ou null.")
    validation = config.get("validation", {})
    if validation.get("deterministic", False):
        if validation.get("method") != "balanced_fixed_per_class":
            raise ValueError("validation.method doit valoir balanced_fixed_per_class.")
        if int(validation["seed"]) < 0:
            raise ValueError("validation.seed doit être positif ou nul.")
        for key in ("samples_per_class", "batch_size"):
            if int(validation[key]) <= 0:
                raise ValueError(f"validation.{key} doit être strictement positif.")
        interval = validation.get("interval_critic_updates")
        if interval is not None and int(interval) <= 0:
            raise ValueError("validation.interval_critic_updates doit être positif ou null.")


# Construit un critique alternatif depuis la configuration effective (ex. projection, P3).
CriticFactory = Callable[[dict[str, Any]], torch.nn.Module]
# Construit le terme additionnel de la perte G depuis la configuration effective (ou None).
GeneratorLossExtraFactory = Callable[[dict[str, Any]], GeneratorLossExtra | None]


def build_models(
    config: dict[str, Any], critic_factory: CriticFactory | None = None,
) -> tuple[Generator, torch.nn.Module]:
    model = config["model"]
    generator = Generator(
        model["latent_dim"], model["n_classes"], model["n_features"],
        model["embedding_dim"], model["generator_hidden_dims"],
    )
    if critic_factory is not None:
        critic = critic_factory(config)
    else:
        critic = Critic(
            model["n_classes"], model["n_features"], model["embedding_dim"],
            model["critic_hidden_dims"],
        )
    return generator, critic


def _resolve_project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _new_run_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}_{uuid.uuid4().hex[:8]}"


def prepare_run_directory(
    run_root: str | Path,
    *,
    run_name: str | None,
    resume_run: str | Path | None,
) -> tuple[Path, str, Path | None]:
    if resume_run is not None:
        run_dir = Path(resume_run)
        if not run_dir.is_dir():
            raise FileNotFoundError(f"Dossier de reprise introuvable : {run_dir}")
        latest = run_dir / "checkpoints" / "latest.pt"
        if not latest.is_file():
            raise FileNotFoundError(f"Checkpoint de reprise introuvable : {latest}")
        return run_dir, run_dir.name, latest

    run_id = run_name or _new_run_id()
    run_dir = Path(run_root) / run_id
    try:
        run_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise FileExistsError(
            f"Le run {run_dir} existe déjà. Utilisez --resume-run explicitement ou changez --run-name."
        ) from exc
    return run_dir, run_id, None


def _save_effective_config(config: dict[str, Any], run_dir: Path) -> None:
    (run_dir / "config_effective.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )


def _write_dry_run_summary(
    run_dir: Path,
    run_id: str,
    config: dict[str, Any],
    generator: Generator,
    critic: torch.nn.Module,
) -> None:
    requested_device = config.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested_device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA demandé mais indisponible.")
    summary = {
        "run_id": run_id,
        "status": "dry_run",
        "seed": int(config["project"]["seed"]),
        "config_effective": config,
        "architecture": {
            "generator": generator.__class__.__name__,
            "critic": critic.__class__.__name__,
            "model": config["model"],
        },
        "trainable_parameters": {
            "generator": count_trainable_parameters(generator),
            "critic": count_trainable_parameters(critic),
        },
        "environment": runtime_environment(device),
        "counters": {
            "critic_updates": 0,
            "generator_updates": 0,
            "examples_processed_total": 0,
        },
        "timing": None,
        "cuda_memory_bytes": {"peak_allocated": None, "peak_reserved": None},
        "latest_metrics": None,
        "error": None,
    }
    (run_dir / "run_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def _record_runner_failure(
    run_dir: Path, run_id: str, config: dict[str, Any], error: BaseException
) -> None:
    path = run_dir / "run_summary.json"
    if path.is_file():
        summary = json.loads(path.read_text(encoding="utf-8"))
        if summary.get("status") in {"failed", "interrupted"}:
            return
    else:
        summary = {
            "run_id": run_id,
            "seed": int(config["project"]["seed"]),
            "config_effective": config,
            "counters": {},
            "timing": None,
            "cuda_memory_bytes": {"peak_allocated": None, "peak_reserved": None},
            "latest_metrics": None,
        }
    summary["status"] = "failed"
    summary["error"] = {
        "type": type(error).__name__,
        "message": str(error),
        "traceback": "".join(traceback.format_exception(error)),
    }
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


def _load_data(config: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    processed_dir = _resolve_project_path(config["paths"]["processed_dir"])
    artifacts_dir = _resolve_project_path(config["paths"]["artifacts_dir"])
    layout = json.loads((artifacts_dir / "matrix_layout.json").read_text(encoding="utf-8"))
    label_to_index = json.loads((artifacts_dir / "label_encoding.json").read_text(encoding="utf-8"))
    features = list(layout["features"])
    if len(features) != int(config["model"]["n_features"]):
        raise ValueError("Le layout et la configuration n'ont pas le même nombre de variables.")

    train = pd.read_parquet(processed_dir / "train_scaled.parquet")
    val = pd.read_parquet(processed_dir / "val_scaled.parquet")
    for name, frame in (("train", train), ("validation", val)):
        missing = set(features + ["label"]) - set(frame.columns)
        if missing:
            raise KeyError(f"{name}: colonnes absentes {sorted(missing)}")
        unknown = set(frame["label"].dropna().unique()) - set(label_to_index)
        if unknown:
            raise ValueError(f"{name}: labels inconnus {sorted(unknown)}")
    return (
        train[features].to_numpy(np.float32),
        train["label"].map(label_to_index).to_numpy(np.int64),
        val[features].to_numpy(np.float32),
        val["label"].map(label_to_index).to_numpy(np.int64),
    )


def _metric_points(
    rows: list[dict[str, Any]], metric: str, *, prefer_critic_updates: bool
) -> tuple[list[float], list[float], str]:
    valid_rows = [row for row in rows if row.get(metric) is not None]
    use_critic_updates = (
        prefer_critic_updates
        and bool(valid_rows)
        and all(row.get("critic_updates") is not None for row in valid_rows)
    )
    x_key = "critic_updates" if use_critic_updates else "epoch"
    points = [
        (float(row[x_key]), float(row[metric]))
        for row in valid_rows
        if row.get(x_key) is not None
        and np.isfinite(float(row[metric]))
        and np.isfinite(float(row[x_key]))
    ]
    if not points:
        return [], [], "Updates critique" if use_critic_updates else "Époque"
    x_values, y_values = zip(*points)
    return list(x_values), list(y_values), "Updates critique" if use_critic_updates else "Époque"


def save_training_curves(
    history: list[dict[str, Any]],
    run_dir: Path,
    *,
    training_history: list[dict[str, Any]] | None = None,
    fixed_budget: bool = False,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures = run_dir / "figures"
    figures.mkdir(exist_ok=True)
    figure, axes = plt.subplots(2, 2, figsize=(11, 8))
    loss_history = training_history if training_history else history
    series = [
        ("critic_loss", loss_history),
        ("generator_loss", loss_history),
        ("gradient_penalty", loss_history),
        ("val_distribution_distance", history),
    ]
    for axis, (column, rows) in zip(axes.flat, series):
        x_values, y_values, x_label = _metric_points(
            rows, column, prefer_critic_updates=fixed_budget,
        )
        if x_values:
            # Le marqueur rend visible une série réduite à une seule observation.
            axis.plot(x_values, y_values, marker="o", linestyle="-")
        else:
            axis.text(
                0.5, 0.5, "Aucune métrique disponible",
                ha="center", va="center", transform=axis.transAxes,
            )
        axis.set_title(column)
        axis.set_xlabel(x_label)
        axis.grid(alpha=0.3)
    figure.tight_layout()
    output_path = figures / "training_curves.png"
    figure.savefig(output_path, dpi=160)
    plt.close(figure)
    return output_path


def run_experiment(
    config_path: str | Path = DEFAULT_CONFIG,
    *,
    run_root: str | Path = DEFAULT_RUN_ROOT,
    run_name: str | None = None,
    resume_run: str | Path | None = None,
    seed: int | None = None,
    critic_updates: int | None = None,
    device: str | None = None,
    dry_run: bool = False,
    critic_factory: CriticFactory | None = None,
    generator_loss_extra_factory: GeneratorLossExtraFactory | None = None,
) -> Path:
    if dry_run and resume_run is not None:
        raise ValueError("--dry-run et --resume-run sont incompatibles.")
    if resume_run is not None:
        stored_config = Path(resume_run) / "config_effective.yaml"
        if not stored_config.is_file():
            raise FileNotFoundError(f"Configuration effective absente : {stored_config}")
        if seed is not None or critic_updates is not None:
            raise ValueError("La seed et le budget ne peuvent pas changer pendant une reprise.")
        config = load_yaml(stored_config)
    else:
        config = copy.deepcopy(load_yaml(config_path))
        if seed is not None:
            config["project"]["seed"] = int(seed)
        if critic_updates is not None:
            config["training"]["critic_updates_budget"] = int(critic_updates)
    if device is not None:
        config["device"] = device
    validate_config(config)

    run_dir, run_id, resume_checkpoint = prepare_run_directory(
        run_root, run_name=run_name, resume_run=resume_run,
    )
    if resume_run is None:
        _save_effective_config(config, run_dir)

    try:
        set_seed(int(config["project"]["seed"]))
        generator, critic = build_models(config, critic_factory=critic_factory)
        if dry_run:
            _write_dry_run_summary(run_dir, run_id, config, generator, critic)
            return run_dir

        x_train, y_train, x_val, y_val = _load_data(config)
        training = config["training"]
        train_loader = create_dataloader(
            x_train, y_train, int(training["batch_size"]),
            balanced=bool(training["balanced_sampling"]),
            seed=int(config["project"]["seed"]),
            num_workers=int(training.get("num_workers", 0)),
            drop_last=True,
        )
        validation_config = config.get("validation", {})
        validation_protocol = None
        if validation_config.get("deterministic", False):
            validation_protocol = build_validation_protocol(
                x_val,
                y_val,
                latent_dim=int(config["model"]["latent_dim"]),
                seed=int(validation_config["seed"]),
                samples_per_class=int(validation_config["samples_per_class"]),
                batch_size=int(validation_config["batch_size"]),
                interval_critic_updates=validation_config.get("interval_critic_updates"),
            )
            save_validation_protocol(
                validation_protocol, run_dir / "validation_protocol.json",
            )
            val_loader = None
        else:
            val_loader = create_dataloader(
                x_val, y_val, int(training["batch_size"]),
                balanced=True,
                seed=int(config["project"]["seed"]) + 1,
                num_workers=int(training.get("num_workers", 0)),
                drop_last=True,
            )
        generator_loss_extra = (
            generator_loss_extra_factory(config)
            if generator_loss_extra_factory is not None else None
        )
        history = train_wgan_gp(
            generator, critic, train_loader, val_loader, config,
            run_dir / "checkpoints",
            resume_from=resume_checkpoint,
            artifact_dir=run_dir,
            run_id=run_id,
            validation_protocol=validation_protocol,
            generator_loss_extra=generator_loss_extra,
        )
        training_metrics_path = run_dir / "checkpoints" / "training_metrics.json"
        training_history = (
            json.loads(training_metrics_path.read_text(encoding="utf-8"))
            if training_metrics_path.is_file() else None
        )
        save_training_curves(
            history,
            run_dir,
            training_history=training_history,
            fixed_budget=training.get("critic_updates_budget") is not None,
        )
        return run_dir
    except BaseException as error:
        _record_runner_failure(run_dir, run_id, config, error)
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--run-root", default=str(DEFAULT_RUN_ROOT))
    parser.add_argument("--run-name")
    parser.add_argument("--resume-run")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--critic-updates", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_dir = run_experiment(
        args.config,
        run_root=args.run_root,
        run_name=args.run_name,
        resume_run=args.resume_run,
        seed=args.seed,
        critic_updates=args.critic_updates,
        device=args.device,
        dry_run=args.dry_run,
    )
    print(f"Run : {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
