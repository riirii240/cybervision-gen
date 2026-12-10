"""Protocole de validation déterministe, indépendant des RNG d'entraînement."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch


@dataclass(frozen=True)
class ValidationProtocol:
    real: torch.Tensor
    labels: torch.Tensor
    latent: torch.Tensor
    batch_size: int
    metadata: dict[str, Any]


def _protocol_fingerprint(
    real: np.ndarray,
    labels: np.ndarray,
    latent: np.ndarray,
    selected_indices: np.ndarray,
    settings: dict[str, Any],
) -> str:
    digest = hashlib.sha256()
    for array in (real, labels, latent, selected_indices):
        contiguous = np.ascontiguousarray(array)
        digest.update(str(contiguous.dtype).encode("ascii"))
        digest.update(np.asarray(contiguous.shape, dtype=np.int64).tobytes())
        digest.update(contiguous.tobytes())
    digest.update(json.dumps(settings, sort_keys=True).encode("utf-8"))
    return digest.hexdigest()


def build_validation_protocol(
    features: np.ndarray | torch.Tensor,
    labels: np.ndarray | torch.Tensor,
    *,
    latent_dim: int,
    seed: int,
    samples_per_class: int,
    batch_size: int,
    interval_critic_updates: int | None = None,
) -> ValidationProtocol:
    """Fige un quota identique de lignes réelles, labels et bruits par classe.

    Toutes les observations disponibles d'une classe rare sont incluses avant de
    compléter avec remplacement. Le nombre de répétitions est exposé dans les
    métadonnées ; elles ne sont jamais comptées comme observations distinctes.
    """
    x = np.asarray(torch.as_tensor(features, dtype=torch.float32).cpu())
    y = np.asarray(torch.as_tensor(labels, dtype=torch.long).reshape(-1).cpu())
    if x.ndim != 2 or len(x) != len(y) or len(x) == 0:
        raise ValueError("features/labels de validation invalides.")
    if latent_dim <= 0 or samples_per_class <= 0 or batch_size <= 0:
        raise ValueError("latent_dim, samples_per_class et batch_size doivent être positifs.")

    classes = np.unique(y)
    if not np.array_equal(classes, np.arange(len(classes))):
        raise ValueError("Les classes de validation doivent être contiguës et commencer à zéro.")

    selection_rng = np.random.default_rng(seed)
    selected_by_class: list[np.ndarray] = []
    class_statistics: dict[str, dict[str, int]] = {}
    for class_index in classes:
        available = np.flatnonzero(y == class_index)
        shuffled = selection_rng.permutation(available)
        if samples_per_class <= len(available):
            selected = shuffled[:samples_per_class]
        else:
            repeated = selection_rng.choice(
                available, size=samples_per_class - len(available), replace=True,
            )
            selected = np.concatenate([shuffled, repeated])
        selected_by_class.append(selected)
        distinct = int(np.unique(selected).size)
        class_statistics[str(int(class_index))] = {
            "available": int(len(available)),
            "selected": int(len(selected)),
            "distinct": distinct,
            "repeated": int(len(selected) - distinct),
        }

    selected_indices = np.concatenate(selected_by_class).astype(np.int64, copy=False)
    # Mélange fixe pour éviter des batches regroupés par classe, sans modifier les quotas.
    selected_indices = selected_indices[selection_rng.permutation(len(selected_indices))]
    selected_real = np.ascontiguousarray(x[selected_indices], dtype=np.float32)
    selected_labels = np.ascontiguousarray(y[selected_indices], dtype=np.int64)

    latent_generator = torch.Generator(device="cpu").manual_seed(seed + 1)
    latent = torch.randn(
        len(selected_indices), latent_dim, generator=latent_generator, dtype=torch.float32,
    ).numpy()
    settings = {
        "version": 1,
        "method": "balanced_fixed_per_class",
        "seed": int(seed),
        "latent_seed": int(seed + 1),
        "samples_per_class": int(samples_per_class),
        "batch_size": int(batch_size),
        "latent_dim": int(latent_dim),
        "n_classes": int(len(classes)),
        "interval_critic_updates": (
            None if interval_critic_updates is None else int(interval_critic_updates)
        ),
    }
    fingerprint = _protocol_fingerprint(
        selected_real, selected_labels, latent, selected_indices, settings,
    )
    metadata = {
        **settings,
        "total_selected": int(len(selected_indices)),
        "total_distinct": int(np.unique(selected_indices).size),
        "total_repeated": int(len(selected_indices) - np.unique(selected_indices).size),
        "class_statistics": class_statistics,
        "fingerprint_sha256": fingerprint,
    }
    return ValidationProtocol(
        real=torch.from_numpy(selected_real.copy()),
        labels=torch.from_numpy(selected_labels.copy()),
        latent=torch.from_numpy(np.ascontiguousarray(latent)),
        batch_size=int(batch_size),
        metadata=metadata,
    )


def save_validation_protocol(protocol: ValidationProtocol, path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(protocol.metadata, indent=2, ensure_ascii=False), encoding="utf-8",
    )


@torch.no_grad()
def evaluate_validation_protocol(
    generator: torch.nn.Module,
    protocol: ValidationProtocol,
    device: torch.device,
) -> float:
    """Applique la formule historique à des batches fixes et reproductibles."""
    was_training = generator.training
    generator.eval()
    distances: list[float] = []
    for start in range(0, len(protocol.labels), protocol.batch_size):
        stop = min(start + protocol.batch_size, len(protocol.labels))
        real = protocol.real[start:stop].to(device)
        labels = protocol.labels[start:stop].to(device)
        latent = protocol.latent[start:stop].to(device)
        fake = generator(latent, labels)
        mean_gap = (real.mean(0) - fake.mean(0)).abs().mean()
        std_gap = (real.std(0, unbiased=False) - fake.std(0, unbiased=False)).abs().mean()
        distances.append(float((mean_gap + std_gap).cpu()))
    generator.train(was_training)
    if not distances:
        raise ValueError("Le protocole de validation ne contient aucune observation.")
    return float(np.mean(distances))
