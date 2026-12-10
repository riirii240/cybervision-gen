"""Exports tabulaires reproductibles pour les ratios synthétique/réel de P2."""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import torch

from .generate import generate_conditioned


ROUNDING_RULE = "half_up: floor(ratio * effectif_train + 0.5)"
DEFAULT_RARE_CLASSES = ("Bot", "PortScan", "DoS Slowhttptest")
DEFAULT_RATIOS = (0.5, 1.0, 2.0)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def synthetic_counts_from_train(
    train_labels: Iterable[str],
    rare_classes: Sequence[str],
    ratio: float,
) -> tuple[dict[str, int], dict[str, int]]:
    """Calcule les effectifs avec un arrondi half-up, depuis le train uniquement."""
    ratio = float(ratio)
    if not math.isfinite(ratio) or ratio <= 0:
        raise ValueError("Le ratio synthétique/réel doit être fini et strictement positif.")
    classes = list(rare_classes)
    if not classes or len(classes) != len(set(classes)):
        raise ValueError("rare_classes doit contenir des noms uniques et non vides.")
    observed = pd.Series(list(train_labels), dtype="object").value_counts()
    missing = [name for name in classes if int(observed.get(name, 0)) <= 0]
    if missing:
        raise ValueError(f"Classes rares absentes du train : {missing}")
    real_counts = {name: int(observed[name]) for name in classes}
    synthetic_counts = {
        name: int(math.floor(ratio * count + 0.5))
        for name, count in real_counts.items()
    }
    return real_counts, synthetic_counts


def _ratio_slug(ratio: float) -> str:
    return f"ratio_{float(ratio):g}".replace(".", "p")


def _safe_component(value: str) -> str:
    component = re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-.")
    if not component:
        raise ValueError("Nom de configuration inutilisable pour un chemin de sortie.")
    return component


def ratio_output_directory(
    output_root: str | Path,
    configuration_name: str,
    training_seed: int,
    ratio: float,
) -> Path:
    return (
        Path(output_root)
        / _safe_component(configuration_name)
        / f"seed_{int(training_seed)}"
        / _ratio_slug(ratio)
    )


def generate_and_export_ratios(
    *,
    generator: torch.nn.Module,
    train_labels: Iterable[str],
    ratios: Sequence[float],
    rare_classes: Sequence[str],
    features: Sequence[str],
    label_to_index: Mapping[str, int],
    scaler: Any,
    feature_schema: Mapping[str, Any],
    checkpoint_path: str | Path,
    config: Mapping[str, Any],
    training_seed: int,
    generation_seed: int,
    output_root: str | Path,
    latent_dim: int,
    device: str | torch.device,
    batch_size: int = 4096,
    checkpoint_critic_updates: int | None = None,
    checkpoint_validation_distance: float | None = None,
    checkpoint_selection_rule: str | None = None,
) -> list[Path]:
    """Génère et exporte chaque ratio dans un dossier nouveau et indépendant."""
    features = list(features)
    rare_classes = list(rare_classes)
    ratios = [float(ratio) for ratio in ratios]
    if len(features) != 63 or len(set(features)) != 63:
        raise ValueError("L'export P2 exige exactement 63 variables tabulaires uniques.")
    scaler_features = list(getattr(scaler, "features_", features))
    if scaler_features != features:
        raise ValueError("L'ordre des variables du scaler diffère du matrix_layout P1.")
    unknown = [name for name in rare_classes if name not in label_to_index]
    if unknown:
        raise ValueError(f"Classes absentes de label_encoding.json : {unknown}")
    if len(ratios) != len(set(ratios)):
        raise ValueError("Les ratios doivent être uniques.")

    configuration_name = str(config.get("project", {}).get("name", "model-a"))
    destinations = [
        ratio_output_directory(output_root, configuration_name, training_seed, ratio)
        for ratio in ratios
    ]
    existing = [str(path) for path in destinations if path.exists()]
    if existing:
        raise FileExistsError(
            "Refus d'écraser des exports existants : " + ", ".join(existing)
        )

    checkpoint = Path(checkpoint_path).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint introuvable : {checkpoint}")
    checkpoint_sha256 = sha256_file(checkpoint)
    train_labels = list(train_labels)
    outputs: list[Path] = []

    for ratio, destination in zip(ratios, destinations):
        real_counts, synthetic_counts = synthetic_counts_from_train(
            train_labels, rare_classes, ratio,
        )
        destination.mkdir(parents=True, exist_ok=False)
        normalized_parts = []
        class_seeds = {}
        for class_name in rare_classes:
            class_index = int(label_to_index[class_name])
            class_seed = int(generation_seed) + class_index
            class_seeds[class_name] = class_seed
            values = generate_conditioned(
                generator,
                class_index,
                synthetic_counts[class_name],
                latent_dim,
                device,
                batch_size,
                seed=class_seed,
            )
            if values.shape != (synthetic_counts[class_name], 63):
                raise RuntimeError(f"Forme générée incorrecte pour {class_name}: {values.shape}")
            part = pd.DataFrame(values, columns=features)
            part["label"] = class_name
            part["label_index"] = class_index
            normalized_parts.append(part)

        normalized = pd.concat(normalized_parts, ignore_index=True)
        raw = scaler.inverse_transform(normalized[features], postprocess=False)
        postprocessed = scaler.inverse_transform(
            normalized[features], postprocess=True, schema=dict(feature_schema),
        )
        for frame in (raw, postprocessed):
            frame["label"] = normalized["label"].to_numpy()
            frame["label_index"] = normalized["label_index"].to_numpy()

        normalized.to_parquet(destination / "synthetic_scaled.parquet", index=False)
        raw.to_parquet(destination / "synthetic_raw.parquet", index=False)
        postprocessed.to_parquet(
            destination / "synthetic_postprocessed.parquet", index=False,
        )
        provenance = {
            "format_version": 1,
            "configuration": dict(config),
            "generator_training_seed": int(training_seed),
            "generation_seed": int(generation_seed),
            "class_generation_seeds": class_seeds,
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": checkpoint_sha256,
            "checkpoint_critic_updates": checkpoint_critic_updates,
            "checkpoint_validation_distance": checkpoint_validation_distance,
            "checkpoint_selection_rule": checkpoint_selection_rule,
            "ratio_synthetic_to_real": ratio,
            "rare_classes": rare_classes,
            "real_train_counts": real_counts,
            "synthetic_counts": synthetic_counts,
            "rounding_rule": ROUNDING_RULE,
            "features": features,
            "label_encoding": dict(label_to_index),
            "exports": {
                "scaled": "synthetic_scaled.parquet",
                "raw_inverse": "synthetic_raw.parquet",
                "postprocessed": "synthetic_postprocessed.parquet",
            },
            "padding_in_tabular_exports": False,
        }
        (destination / "provenance.json").write_text(
            json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8",
        )
        outputs.append(destination)
    return outputs
