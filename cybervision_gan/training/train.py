"""Boucle d'entraînement reproductible du WGAN-GP conditionnel."""
from __future__ import annotations

import json
import random
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from .gradient_penalty import gradient_penalty
from .instrumentation import RunInstrumentation
from .validation import ValidationProtocol, evaluate_validation_protocol

# Terme optionnel ajouté à la perte du générateur (point d'extension, ex. plausibilité P3) :
# (generated, labels) -> (tenseur scalaire différentiable, {nom: valeur à journaliser}).
GeneratorLossExtra = Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, dict[str, Any]]]


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Fixe les générateurs pseudo-aléatoires Python, NumPy, CPU et CUDA."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def create_dataloader(
    features: np.ndarray | torch.Tensor,
    labels: np.ndarray | torch.Tensor,
    batch_size: int,
    *,
    balanced: bool,
    seed: int,
    num_workers: int = 0,
    drop_last: bool = True,
) -> DataLoader:
    """Crée un chargeur, avec tirage uniforme entre classes si ``balanced=True``.

    Le poids d'une ligne est l'inverse de l'effectif de sa classe. Ce choix expose
    régulièrement le critique et le générateur aux classes rares, sans modifier les
    fichiers ni les partitions. La validation peut employer la même règle pour que
    chaque classe contribue équitablement au critère de checkpoint.
    """
    x = torch.as_tensor(features, dtype=torch.float32)
    y = torch.as_tensor(labels, dtype=torch.long).reshape(-1)
    if x.ndim != 2 or x.shape[0] != y.shape[0] or x.shape[0] == 0:
        raise ValueError("features/labels doivent décrire un tableau non vide (N, F)/(N,).")
    generator = torch.Generator().manual_seed(seed)
    dataset = TensorDataset(x, y)
    if balanced:
        counts = torch.bincount(y)
        if (counts == 0).any():
            raise ValueError("Les indices de classes doivent être contigus et toutes les classes présentes.")
        weights = counts.sum().double() / counts[y].double()
        sampler = WeightedRandomSampler(weights, len(dataset), replacement=True, generator=generator)
        return DataLoader(
            dataset, batch_size=batch_size, sampler=sampler, drop_last=drop_last,
            num_workers=num_workers, pin_memory=torch.cuda.is_available(),
        )
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=True, generator=generator,
        drop_last=drop_last, num_workers=num_workers, pin_memory=torch.cuda.is_available(),
    )


def _rng_state() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _restore_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if torch.cuda.is_available() and state.get("cuda") is not None:
        torch.cuda.set_rng_state_all(
            [rng_state.cpu() for rng_state in state["cuda"]]
        )


def _save_checkpoint(
    path: Path,
    generator: torch.nn.Module,
    critic: torch.nn.Module,
    opt_g: torch.optim.Optimizer,
    opt_c: torch.optim.Optimizer,
    epoch: int,
    global_step: int,
    config: dict[str, Any],
    history: list[dict[str, Any]],
    training_history: list[dict[str, Any]],
    best_val: float,
    training_state: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    payload = {
            "epoch": epoch,
            "global_step": global_step,
            "generator": generator.state_dict(),
            "critic": critic.state_dict(),
            "optimizer_g": opt_g.state_dict(),
            "optimizer_c": opt_c.state_dict(),
            "config": config,
            "history": history,
            "training_history": training_history,
            "best_val": best_val,
            "rng_state": _rng_state(),
            "critic_updates": training_state["critic_updates"],
            "generator_updates": training_state["generator_updates"],
            "critic_examples_processed": training_state["critic_examples_processed"],
            "generator_examples_processed": training_state["generator_examples_processed"],
            "examples_processed_known": training_state["examples_processed_known"],
            "elapsed_seconds": training_state["elapsed_seconds"],
            "budget_state": training_state["budget_state"],
            "loss_accumulator": training_state["loss_accumulator"],
            "validation_protocol": training_state["validation_protocol"],
        }
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        temporary.write_text(
            json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _read_checkpoint(
    path: str | Path, map_location: str | torch.device = "cpu"
) -> dict[str, Any]:
    try:
        return torch.load(Path(path), map_location=map_location, weights_only=False)
    except TypeError:  # PyTorch < 2.6
        return torch.load(Path(path), map_location=map_location)


def load_checkpoint(
    path: str | Path,
    generator: torch.nn.Module,
    critic: torch.nn.Module | None = None,
    optimizer_g: torch.optim.Optimizer | None = None,
    optimizer_c: torch.optim.Optimizer | None = None,
    *,
    map_location: str | torch.device = "cpu",
    restore_rng: bool = False,
) -> dict[str, Any]:
    """Charge un checkpoint produit localement par ce module."""
    state = _read_checkpoint(path, map_location)
    generator.load_state_dict(state["generator"])
    if critic is not None:
        critic.load_state_dict(state["critic"])
    if optimizer_g is not None:
        optimizer_g.load_state_dict(state["optimizer_g"])
    if optimizer_c is not None:
        optimizer_c.load_state_dict(state["optimizer_c"])
    if restore_rng:
        _restore_rng_state(state["rng_state"])
    return state


@torch.no_grad()
def validate_generator(
    generator: torch.nn.Module,
    val_loader: DataLoader | None,
    latent_dim: int,
    device: torch.device,
    max_batches: int | None = None,
) -> float:
    """Distance moyenne des moyennes/écarts-types, par batch validation.

    Elle ne touche jamais au test. Plus elle est faible, plus les deux premiers
    moments conditionnels synthétiques se rapprochent de la validation réelle.
    """
    was_training = generator.training
    generator.eval()
    distances: list[float] = []
    for index, (real, labels) in enumerate(val_loader):
        if max_batches is not None and index >= max_batches:
            break
        real, labels = real.to(device), labels.to(device)
        fake = generator(torch.randn(real.shape[0], latent_dim, device=device), labels)
        mean_gap = (real.mean(0) - fake.mean(0)).abs().mean()
        std_gap = (real.std(0, unbiased=False) - fake.std(0, unbiased=False)).abs().mean()
        distances.append(float((mean_gap + std_gap).cpu()))
    generator.train(was_training)
    if not distances:
        raise ValueError("Le DataLoader de validation n'a produit aucun batch.")
    return float(np.mean(distances))


def _ensure_finite_gradients(module: torch.nn.Module, name: str) -> None:
    gradients = [p.grad for p in module.parameters() if p.grad is not None]
    if not gradients:
        raise RuntimeError(f"Aucun gradient calculé pour {name}.")
    if not all(torch.isfinite(g).all() for g in gradients):
        raise FloatingPointError(f"Gradient NaN/infini détecté dans {name}.")


def train_wgan_gp(
    generator: torch.nn.Module,
    critic: torch.nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader | None,
    config: dict[str, Any],
    checkpoint_dir: str | Path,
    *,
    resume_from: str | Path | None = None,
    smoke_test: bool = False,
    artifact_dir: str | Path | None = None,
    run_id: str | None = None,
    validation_protocol: ValidationProtocol | None = None,
    generator_loss_extra: GeneratorLossExtra | None = None,
) -> list[dict[str, Any]]:
    """Entraîne le modèle A et sélectionne ``best.pt`` uniquement sur validation.

    ``generator_loss_extra`` (optionnel) ajoute un terme à la perte du générateur, et
    seulement à elle : le critique, le budget, la validation et la sélection ne changent
    pas. Ses détails sont moyennés par update G dans ``training_metrics.json``. Avec
    ``None`` (défaut), l'entraînement est bit à bit identique au modèle A.

    Si ``training.critic_updates_budget`` est nul ou absent, le comportement historique
    par époques est conservé. Sinon, le compteur global du critique s'arrête exactement
    à ce budget. G est mis à jour lorsque ce compteur devient divisible par
    ``n_critic`` ; un reste de budget ne crée donc pas une mise à jour G partielle.
    """
    cfg = config
    train_cfg = cfg["training"]
    device = torch.device(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    generator.to(device)
    critic.to(device)
    opt_g = torch.optim.Adam(generator.parameters(), lr=train_cfg["lr_g"], betas=tuple(train_cfg["betas"]))
    opt_c = torch.optim.Adam(critic.parameters(), lr=train_cfg["lr_c"], betas=tuple(train_cfg["betas"]))
    checkpoint_dir = Path(checkpoint_dir)
    artifact_dir = Path(artifact_dir) if artifact_dir is not None else checkpoint_dir
    start_epoch, history, training_history, best_val = 0, [], [], float("inf")
    critic_updates = generator_updates = 0
    critic_examples = generator_examples = 0
    examples_processed_known = True
    elapsed_before_resume = 0.0

    if resume_from is not None:
        state = _read_checkpoint(resume_from, device)
        stored_config = state["config"]
        if stored_config.get("model") != cfg.get("model"):
            raise ValueError("Le checkpoint et la configuration ont des architectures différentes.")
        if stored_config.get("project", {}).get("seed") != cfg.get("project", {}).get("seed"):
            raise ValueError("La seed du checkpoint ne correspond pas à la configuration de reprise.")
        if stored_config.get("training") != cfg.get("training"):
            raise ValueError("Les hyperparamètres ou le budget diffèrent du checkpoint repris.")
        if stored_config.get("validation", {}) != cfg.get("validation", {}):
            raise ValueError("La configuration de validation diffère du checkpoint repris.")
        start_epoch = int(state["epoch"]) + 1
        critic_updates = int(state.get("critic_updates", state.get("global_step", 0)))
        history = list(state.get("history", []))
        training_history = list(state.get("training_history", []))
        best_val = float(state.get("best_val", float("inf")))
        stored_validation = state.get("validation_protocol")
        stored_fingerprint = (
            stored_validation.get("fingerprint_sha256")
            if isinstance(stored_validation, dict) else None
        )
        current_fingerprint = (
            validation_protocol.metadata.get("fingerprint_sha256")
            if validation_protocol is not None else None
        )
        if stored_fingerprint is not None and current_fingerprint != stored_fingerprint:
            raise ValueError(
                "Empreinte du protocole de validation incompatible avec le checkpoint."
            )
        if stored_fingerprint is None and current_fingerprint is not None:
            print(
                "Checkpoint ancien sans empreinte de validation : la meilleure distance "
                "est réinitialisée avant comparaison avec le nouveau protocole."
            )
            best_val = float("inf")
        generator.load_state_dict(state["generator"])
        critic.load_state_dict(state["critic"])
        opt_g.load_state_dict(state["optimizer_g"])
        opt_c.load_state_dict(state["optimizer_c"])
        _restore_rng_state(state["rng_state"])
        elapsed_before_resume = float(state.get("elapsed_seconds", 0.0))
        if "critic_examples_processed" in state and "generator_examples_processed" in state:
            critic_examples = int(state["critic_examples_processed"])
            generator_examples = int(state["generator_examples_processed"])
            examples_processed_known = bool(state.get("examples_processed_known", True))
        else:
            # Un ancien checkpoint ne permet pas de reconstruire exactement les tailles
            # des batches ; les nouveaux exemples restent comptés séparément.
            examples_processed_known = False

    n_critic = int(train_cfg["n_critic"])
    if n_critic <= 0:
        raise ValueError("training.n_critic doit être strictement positif.")
    if resume_from is not None:
        generator_updates = int(state.get("generator_updates", critic_updates // n_critic))

    raw_budget = train_cfg.get("critic_updates_budget")
    critic_budget = None if raw_budget is None else int(raw_budget)
    if critic_budget is not None and critic_budget <= 0:
        raise ValueError("training.critic_updates_budget doit être positif ou null.")
    if critic_budget is not None and critic_updates > critic_budget:
        raise ValueError(
            f"Le checkpoint contient {critic_updates} updates critique, au-delà du budget {critic_budget}."
        )

    end_epoch = start_epoch + 1 if smoke_test else int(train_cfg["epochs"])
    smoke_limit = int(train_cfg.get("smoke_batches", n_critic)) if smoke_test else None
    fixed_budget_active = critic_budget is not None
    validation_config = cfg.get("validation", {})
    raw_validation_interval = validation_config.get("interval_critic_updates")
    validation_interval = (
        None if raw_validation_interval is None else int(raw_validation_interval)
    )
    if validation_interval is not None and validation_interval <= 0:
        raise ValueError("validation.interval_critic_updates doit être positif ou null.")
    fixed_interval_validation = fixed_budget_active and validation_interval is not None
    target_critic_updates = critic_budget
    if smoke_limit is not None:
        smoke_target = critic_updates + smoke_limit
        target_critic_updates = min(target_critic_updates, smoke_target) if fixed_budget_active else smoke_target

    gp_weight = float(train_cfg["gp_weight"])
    latent_dim = int(cfg["model"]["latent_dim"])
    log_interval = int(train_cfg.get("log_interval_updates", 1000))
    if log_interval <= 0:
        raise ValueError("training.log_interval_updates doit être strictement positif.")
    loss_log_interval = int(train_cfg.get("loss_log_interval_updates", log_interval))
    if loss_log_interval <= 0:
        raise ValueError("training.loss_log_interval_updates doit être strictement positif.")
    raw_checkpoint_interval = train_cfg.get("checkpoint_interval_updates")
    checkpoint_update_interval = (
        None if raw_checkpoint_interval is None else int(raw_checkpoint_interval)
    )
    if checkpoint_update_interval is not None and checkpoint_update_interval <= 0:
        raise ValueError("training.checkpoint_interval_updates doit être positif ou null.")

    empty_loss_accumulator = {
        "critic_loss_sum": 0.0,
        "gradient_penalty_sum": 0.0,
        "generator_loss_sum": 0.0,
        "critic_observations": 0,
        "generator_observations": 0,
    }
    loss_accumulator = dict(empty_loss_accumulator)
    extra_sums: dict[str, float] = {}
    if resume_from is not None:
        restored_accumulator = state.get("loss_accumulator")
        if isinstance(restored_accumulator, dict):
            for key in empty_loss_accumulator:
                if key in restored_accumulator:
                    loss_accumulator[key] = restored_accumulator[key]
            extra_sums = {
                str(name): float(value)
                for name, value in restored_accumulator.get("generator_extra_sums", {}).items()
            }

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    training_metrics_path = checkpoint_dir / "training_metrics.json"

    def write_training_history() -> None:
        _atomic_write_json(training_metrics_path, training_history)

    def flush_training_losses() -> None:
        nonlocal loss_accumulator, extra_sums
        critic_observations = int(loss_accumulator["critic_observations"])
        if critic_observations == 0:
            return
        generator_observations = int(loss_accumulator["generator_observations"])
        record = (
            {
                "epoch": float(epoch),
                "critic_updates": critic_updates,
                "generator_updates": generator_updates,
                "critic_loss": float(loss_accumulator["critic_loss_sum"]) / critic_observations,
                "generator_loss": (
                    float(loss_accumulator["generator_loss_sum"]) / generator_observations
                    if generator_observations else None
                ),
                "gradient_penalty": (
                    float(loss_accumulator["gradient_penalty_sum"]) / critic_observations
                ),
                "critic_observations": critic_observations,
                "generator_observations": generator_observations,
            }
        )
        for name, total in extra_sums.items():
            record[name] = total / generator_observations if generator_observations else None
        training_history.append(record)
        loss_accumulator = dict(empty_loss_accumulator)
        extra_sums = {}
        write_training_history()

    write_training_history()
    if resume_from is not None:
        # Le checkpoint restauré est la source de vérité après une interruption.
        _atomic_write_json(checkpoint_dir / "metrics.json", history)

    instrumentation = RunInstrumentation(
        artifact_dir,
        run_id=run_id,
        config=cfg,
        generator=generator,
        critic=critic,
        device=device,
        resume=resume_from is not None,
    )
    training_started_perf = time.perf_counter()
    examples_this_run = 0
    latest_metrics = history[-1] if history else None

    def counters() -> dict[str, Any]:
        known_total = critic_examples + generator_examples if examples_processed_known else None
        return {
            "critic_updates": critic_updates,
            "generator_updates": generator_updates,
            "critic_examples_processed": critic_examples if examples_processed_known else None,
            "generator_examples_processed": generator_examples if examples_processed_known else None,
            "examples_processed_total": known_total,
            "examples_processed_this_run": examples_this_run,
            "examples_processed_known": examples_processed_known,
            "critic_updates_budget": critic_budget,
            "budget_mode": "critic_updates" if fixed_budget_active else "epochs",
        }

    def checkpoint_state() -> dict[str, Any]:
        return {
            "critic_updates": critic_updates,
            "generator_updates": generator_updates,
            "critic_examples_processed": critic_examples,
            "generator_examples_processed": generator_examples,
            "examples_processed_known": examples_processed_known,
            "elapsed_seconds": elapsed_before_resume + (time.perf_counter() - training_started_perf),
            "budget_state": {
                "mode": "critic_updates" if fixed_budget_active else "epochs",
                "critic_updates_budget": critic_budget,
                "n_critic": n_critic,
            },
            "loss_accumulator": (
                {**loss_accumulator, "generator_extra_sums": dict(extra_sums)}
                if generator_loss_extra is not None else dict(loss_accumulator)
            ),
            "validation_protocol": (
                validation_protocol.metadata if validation_protocol is not None else None
            ),
        }

    last_validation_update = (
        int(history[-1]["critic_updates"])
        if history and history[-1].get("critic_updates") is not None else None
    )
    last_checkpoint_update = critic_updates if resume_from is not None else None

    def save_latest_checkpoint(epoch: int, *, force: bool = False) -> None:
        nonlocal last_checkpoint_update
        if not force and last_checkpoint_update == critic_updates:
            return
        state = checkpoint_state()
        _save_checkpoint(
            checkpoint_dir / "latest.pt", generator, critic, opt_g, opt_c,
            epoch, critic_updates, cfg, history, training_history, best_val, state,
        )
        last_checkpoint_update = critic_updates

    def record_validation(
        epoch: int,
        *,
        epoch_boundary: bool,
        loss_sums: dict[str, float] | None,
        critic_observations: int,
        generator_observations: int,
    ) -> None:
        nonlocal best_val, latest_metrics, last_validation_update
        if last_validation_update == critic_updates:
            return
        if validation_protocol is not None:
            val_distance = evaluate_validation_protocol(
                generator, validation_protocol, device,
            )
        else:
            if val_loader is None:
                raise ValueError("DataLoader ou protocole de validation requis.")
            val_distance = validate_generator(
                generator, val_loader, latent_dim, device,
                max_batches=int(train_cfg.get("validation_batches", 50)),
            )
        latest_metrics = {
            "epoch": float(epoch),
            "critic_loss": (
                loss_sums["critic_loss"] / critic_observations
                if loss_sums is not None and critic_observations else None
            ),
            "generator_loss": (
                loss_sums["generator_loss"] / generator_observations
                if loss_sums is not None and generator_observations else None
            ),
            "gradient_penalty": (
                loss_sums["gradient_penalty"] / critic_observations
                if loss_sums is not None and critic_observations else None
            ),
            "val_distribution_distance": val_distance,
            "critic_updates": critic_updates,
            "generator_updates": generator_updates,
            "critic_examples_processed": critic_examples if examples_processed_known else None,
            "generator_examples_processed": generator_examples if examples_processed_known else None,
            "validation_protocol_sha256": (
                validation_protocol.metadata["fingerprint_sha256"]
                if validation_protocol is not None else None
            ),
        }
        history.append(latest_metrics)
        print(json.dumps(latest_metrics, ensure_ascii=False))
        last_validation_update = critic_updates

        if val_distance < best_val:
            best_val = val_distance
            state = checkpoint_state()
            _save_checkpoint(
                checkpoint_dir / "best.pt", generator, critic, opt_g, opt_c,
                epoch, critic_updates, cfg, history, training_history, best_val, state,
            )
        # Une validation ajoute une métrique au checkpoint, même si un latest
        # périodique existe déjà pour le même compteur.
        save_latest_checkpoint(epoch, force=True)
        checkpoint_interval = int(train_cfg.get("checkpoint_every", 10))
        if epoch_boundary and checkpoint_interval > 0 and (epoch + 1) % checkpoint_interval == 0:
            state = checkpoint_state()
            _save_checkpoint(
                checkpoint_dir / f"epoch_{epoch + 1:04d}.pt",
                generator, critic, opt_g, opt_c,
                epoch, critic_updates, cfg, history, training_history, best_val, state,
            )
        _atomic_write_json(checkpoint_dir / "metrics.json", history)

    try:
        if fixed_budget_active and critic_updates >= critic_budget:
            print(f"Budget critique déjà atteint au checkpoint ({critic_updates}/{critic_budget}).")
            if last_validation_update != critic_updates:
                record_validation(
                    max(start_epoch - 1, 0),
                    epoch_boundary=False,
                    loss_sums=None,
                    critic_observations=0,
                    generator_observations=0,
                )
            instrumentation.finalize(
                "completed", counters=counters(), latest_metrics=latest_metrics,
                elapsed_before_resume=elapsed_before_resume,
            )
            return history
        if not fixed_budget_active and start_epoch >= end_epoch:
            print(f"Entraînement déjà terminé au checkpoint (époque {start_epoch - 1}).")
            instrumentation.finalize(
                "completed", counters=counters(), latest_metrics=latest_metrics,
                elapsed_before_resume=elapsed_before_resume,
            )
            return history

        epoch = start_epoch
        while True:
            if fixed_budget_active and critic_updates >= int(target_critic_updates):
                break
            if not fixed_budget_active and epoch >= end_epoch:
                break
            if smoke_test and epoch >= end_epoch:
                break

            generator.train()
            critic.train()
            sums = {"critic_loss": 0.0, "generator_loss": 0.0, "gradient_penalty": 0.0}
            n_batches = n_g_updates = 0

            for batch_index, (real, labels) in enumerate(train_loader):
                if target_critic_updates is not None and critic_updates >= target_critic_updates:
                    break
                real, labels = real.to(device, non_blocking=True), labels.to(device, non_blocking=True)
                batch_size = real.shape[0]

                opt_c.zero_grad(set_to_none=True)
                with torch.no_grad():
                    fake = generator(torch.randn(batch_size, latent_dim, device=device), labels)
                real_score = critic(real, labels)
                fake_score = critic(fake, labels)
                gp = gradient_penalty(critic, real, fake, labels)
                critic_loss = fake_score.mean() - real_score.mean() + gp_weight * gp
                critic_loss.backward()
                _ensure_finite_gradients(critic, "le critique")
                opt_c.step()

                critic_loss_value = float(critic_loss.detach().cpu())
                gradient_penalty_value = float(gp.detach().cpu())

                critic_updates += 1
                critic_examples += batch_size
                examples_this_run += batch_size

                # Planification globale : aucune remise à zéro à la frontière d'époque.
                if critic_updates % n_critic == 0:
                    for parameter in critic.parameters():
                        parameter.requires_grad_(False)
                    opt_g.zero_grad(set_to_none=True)
                    generated = generator(torch.randn(batch_size, latent_dim, device=device), labels)
                    generator_loss = -critic(generated, labels).mean()
                    if generator_loss_extra is not None:
                        extra, extra_details = generator_loss_extra(generated, labels)
                        generator_loss = generator_loss + extra
                        for name, value in extra_details.items():
                            extra_sums[name] = extra_sums.get(name, 0.0) + float(value)
                    generator_loss.backward()
                    _ensure_finite_gradients(generator, "le générateur")
                    opt_g.step()
                    for parameter in critic.parameters():
                        parameter.requires_grad_(True)
                    sums["generator_loss"] += float(generator_loss.detach().cpu())
                    loss_accumulator["generator_loss_sum"] += float(
                        generator_loss.detach().cpu()
                    )
                    loss_accumulator["generator_observations"] += 1
                    n_g_updates += 1
                    generator_updates += 1
                    generator_examples += batch_size
                    examples_this_run += batch_size

                sums["critic_loss"] += critic_loss_value
                sums["gradient_penalty"] += gradient_penalty_value
                loss_accumulator["critic_loss_sum"] += critic_loss_value
                loss_accumulator["gradient_penalty_sum"] += gradient_penalty_value
                loss_accumulator["critic_observations"] += 1
                n_batches += 1

                if critic_updates % log_interval == 0:
                    instrumentation.log_interval(counters())
                if critic_updates % loss_log_interval == 0:
                    flush_training_losses()
                if fixed_interval_validation and (
                    critic_updates % validation_interval == 0
                    or critic_updates >= int(target_critic_updates)
                ):
                    if critic_updates >= int(target_critic_updates):
                        flush_training_losses()
                    record_validation(
                        epoch,
                        epoch_boundary=False,
                        loss_sums=None,
                        critic_observations=0,
                        generator_observations=0,
                    )
                target_reached = (
                    target_critic_updates is not None
                    and critic_updates >= int(target_critic_updates)
                )
                epoch_boundary_pending = (
                    not fixed_interval_validation
                    and batch_index + 1 >= len(train_loader)
                )
                if (
                    checkpoint_update_interval is not None
                    and critic_updates % checkpoint_update_interval == 0
                    and not target_reached
                    and not epoch_boundary_pending
                ):
                    save_latest_checkpoint(epoch)

            if n_batches == 0:
                raise RuntimeError("Aucun batch complet traité ; réduisez batch_size ou vérifiez les données.")
            if not fixed_budget_active and n_g_updates == 0:
                raise RuntimeError("Aucune mise à jour générateur ; vérifiez n_critic et le DataLoader.")

            run_will_stop = (
                (fixed_budget_active and critic_updates >= int(target_critic_updates))
                or (not fixed_budget_active and epoch + 1 >= end_epoch)
                or (smoke_test and epoch + 1 >= end_epoch)
            )
            if run_will_stop:
                # Conserve uniquement le dernier intervalle partiel réellement observé.
                flush_training_losses()

            if not fixed_interval_validation:
                record_validation(
                    epoch,
                    epoch_boundary=True,
                    loss_sums=sums,
                    critic_observations=n_batches,
                    generator_observations=n_g_updates,
                )
            epoch += 1

        if examples_this_run > instrumentation.interval_started_examples:
            instrumentation.log_interval(counters())
        instrumentation.finalize(
            "completed", counters=counters(), latest_metrics=latest_metrics,
            elapsed_before_resume=elapsed_before_resume,
        )
        return history
    except KeyboardInterrupt as error:
        instrumentation.finalize(
            "interrupted", counters=counters(), latest_metrics=latest_metrics,
            elapsed_before_resume=elapsed_before_resume, error=error,
        )
        raise
    except BaseException as error:
        instrumentation.finalize(
            "failed", counters=counters(), latest_metrics=latest_metrics,
            elapsed_before_resume=elapsed_before_resume, error=error,
        )
        raise
