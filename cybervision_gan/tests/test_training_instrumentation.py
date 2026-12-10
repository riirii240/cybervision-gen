import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

import cybervision_gan.training.train as train_module
from cybervision_gan.experiments.runner import run_experiment
from cybervision_gan.models import Critic, Generator
from cybervision_gan.training.instrumentation import count_trainable_parameters, runtime_environment
from cybervision_gan.training.train import create_dataloader, train_wgan_gp
from cybervision_gan.training.validation import build_validation_protocol


def tiny_config(*, budget, epochs=2, n_critic=2):
    return {
        "project": {"name": "test", "seed": 7, "priority_classes": []},
        "paths": {"processed_dir": "missing", "artifacts_dir": "missing"},
        "model": {
            "latent_dim": 3,
            "n_classes": 2,
            "n_features": 4,
            "embedding_dim": 2,
            "generator_hidden_dims": [8],
            "critic_hidden_dims": [8],
        },
        "training": {
            "epochs": epochs,
            "batch_size": 4,
            "n_critic": n_critic,
            "gp_weight": 10.0,
            "lr_g": 1e-4,
            "lr_c": 1e-4,
            "betas": [0.0, 0.9],
            "balanced_sampling": False,
            "num_workers": 0,
            "checkpoint_every": 0,
            "validation_batches": 1,
            "smoke_batches": n_critic,
            "critic_updates_budget": budget,
            "loss_log_interval_updates": 2,
            "log_interval_updates": 2,
        },
        "generation": {"batch_size": 8},
        "device": "cpu",
    }


def tiny_models(config):
    model = config["model"]
    return (
        Generator(
            model["latent_dim"], model["n_classes"], model["n_features"],
            model["embedding_dim"], model["generator_hidden_dims"],
        ),
        Critic(
            model["n_classes"], model["n_features"], model["embedding_dim"],
            model["critic_hidden_dims"],
        ),
    )


def tiny_loaders(*, val_rows=8):
    rng = np.random.default_rng(11)
    train_x = rng.normal(size=(12, 4)).astype(np.float32)
    train_y = np.arange(12, dtype=np.int64) % 2
    val_x = rng.normal(size=(val_rows, 4)).astype(np.float32)
    val_y = np.arange(val_rows, dtype=np.int64) % 2
    return (
        create_dataloader(train_x, train_y, 4, balanced=False, seed=1, num_workers=0),
        create_dataloader(val_x, val_y, 4, balanced=False, seed=2, num_workers=0),
    )


def run_tiny(tmp_path: Path, config, *, resume_from=None):
    generator, critic = tiny_models(config)
    train_loader, val_loader = tiny_loaders()
    run_dir = tmp_path / "run"
    checkpoint_dir = run_dir / "checkpoints"
    history = train_wgan_gp(
        generator, critic, train_loader, val_loader, config, checkpoint_dir,
        resume_from=resume_from, artifact_dir=run_dir, run_id="tiny-run",
    )
    summary = json.loads((run_dir / "run_summary.json").read_text(encoding="utf-8"))
    return history, summary, checkpoint_dir


def test_fixed_budget_ratio_counters_and_artifacts(tmp_path):
    history, summary, checkpoints = run_tiny(tmp_path, tiny_config(budget=5))

    assert summary["status"] == "completed"
    assert summary["counters"]["critic_updates"] == 5
    assert summary["counters"]["generator_updates"] == 2
    assert summary["counters"]["critic_examples_processed"] == 20
    assert summary["counters"]["generator_examples_processed"] == 8
    assert summary["counters"]["examples_processed_total"] == 28
    assert history[-1]["critic_updates"] == 5
    assert history[-1]["generator_updates"] == 2
    assert (checkpoints / "latest.pt").is_file()
    assert (checkpoints / "best.pt").is_file()
    assert (checkpoints / "metrics.json").is_file()
    training_metrics = json.loads(
        (checkpoints / "training_metrics.json").read_text(encoding="utf-8")
    )
    assert [row["critic_updates"] for row in training_metrics] == [2, 4, 5]
    assert training_metrics[-1]["critic_observations"] == 1
    assert training_metrics[-1]["generator_observations"] == 0
    assert training_metrics[-1]["generator_loss"] is None
    assert all(np.isfinite(row["critic_loss"]) for row in training_metrics)
    assert all(np.isfinite(row["gradient_penalty"]) for row in training_metrics)
    assert summary["cuda_memory_bytes"] == {"peak_allocated": None, "peak_reserved": None}
    assert summary["environment"]["gpu_name"] is None


def test_historical_epoch_mode_is_preserved(tmp_path):
    history, summary, _ = run_tiny(tmp_path, tiny_config(budget=None, epochs=2))

    assert len(history) == 2
    assert summary["counters"]["budget_mode"] == "epochs"
    assert summary["counters"]["critic_updates"] == 6
    assert summary["counters"]["generator_updates"] == 3


@pytest.mark.parametrize(
    ("budget", "expected_updates"),
    [(7, [3, 6, 7]), (6, [3, 6])],
)
def test_fixed_validation_frequency_and_final_without_duplicates(
    tmp_path, budget, expected_updates
):
    config = tiny_config(budget=budget)
    config["validation"] = {
        "deterministic": False,
        "interval_critic_updates": 3,
    }

    history, summary, _ = run_tiny(tmp_path, config)

    assert summary["status"] == "completed"
    assert [row["critic_updates"] for row in history] == expected_updates
    assert len({row["critic_updates"] for row in history}) == len(history)


def test_periodic_checkpoints_are_independent_from_validation(tmp_path, monkeypatch):
    config = tiny_config(budget=5)
    config["training"]["checkpoint_interval_updates"] = 2
    config["validation"] = {
        "deterministic": False,
        "interval_critic_updates": 3,
    }
    latest_updates = []
    original_save = train_module._save_checkpoint

    def record_save(path, *args, **kwargs):
        if Path(path).name == "latest.pt":
            latest_updates.append(int(args[5]))
        return original_save(path, *args, **kwargs)

    monkeypatch.setattr(train_module, "_save_checkpoint", record_save)

    history, summary, checkpoints = run_tiny(tmp_path, config)

    assert summary["status"] == "completed"
    assert [row["critic_updates"] for row in history] == [3, 5]
    assert latest_updates == [2, 3, 4, 5]
    state = torch.load(checkpoints / "latest.pt", map_location="cpu", weights_only=False)
    assert state["critic_updates"] == 5


def test_interruption_resumes_from_last_periodic_checkpoint_without_duplicates(tmp_path):
    config = tiny_config(budget=6)
    config["training"]["checkpoint_interval_updates"] = 2
    config["validation"] = {
        "deterministic": False,
        "interval_critic_updates": 4,
    }
    generator, critic = tiny_models(config)
    base_train_loader, val_loader = tiny_loaders()

    class InterruptAfterOneEpoch:
        def __len__(self):
            return len(base_train_loader)

        def __iter__(self):
            yield from base_train_loader
            raise KeyboardInterrupt("interruption volontaire de test")

    run_dir = tmp_path / "interrupted"
    checkpoints = run_dir / "checkpoints"
    with pytest.raises(KeyboardInterrupt, match="volontaire"):
        train_wgan_gp(
            generator,
            critic,
            InterruptAfterOneEpoch(),
            val_loader,
            config,
            checkpoints,
            artifact_dir=run_dir,
            run_id="interrupted",
        )

    interrupted_summary = json.loads(
        (run_dir / "run_summary.json").read_text(encoding="utf-8")
    )
    saved_state = torch.load(
        checkpoints / "latest.pt", map_location="cpu", weights_only=False,
    )
    assert interrupted_summary["status"] == "interrupted"
    assert interrupted_summary["counters"]["critic_updates"] == 3
    assert saved_state["critic_updates"] == 2

    # Simule des JSON en avance ou incohérents : le checkpoint doit les réconcilier.
    (checkpoints / "metrics.json").write_text(
        json.dumps([{"critic_updates": 999}]), encoding="utf-8"
    )
    (checkpoints / "training_metrics.json").write_text(
        json.dumps([{"critic_updates": 999}]), encoding="utf-8"
    )

    resumed_generator, resumed_critic = tiny_models(config)
    resumed_train_loader, resumed_val_loader = tiny_loaders()
    resumed_history = train_wgan_gp(
        resumed_generator,
        resumed_critic,
        resumed_train_loader,
        resumed_val_loader,
        config,
        checkpoints,
        resume_from=checkpoints / "latest.pt",
        artifact_dir=run_dir,
        run_id="interrupted",
    )
    resumed_summary = json.loads(
        (run_dir / "run_summary.json").read_text(encoding="utf-8")
    )

    continuous_history, continuous_summary, _ = run_tiny(
        tmp_path / "continuous", config
    )
    assert resumed_summary["status"] == "completed"
    assert resumed_summary["counters"]["critic_updates"] == 6
    assert resumed_summary["counters"]["generator_updates"] == 3
    assert [row["critic_updates"] for row in resumed_history] == [4, 6]
    assert len({row["critic_updates"] for row in resumed_history}) == len(resumed_history)
    restored_training_history = json.loads(
        (checkpoints / "training_metrics.json").read_text(encoding="utf-8")
    )
    assert [row["critic_updates"] for row in restored_training_history] == [2, 4, 6]
    assert all(row["critic_updates"] != 999 for row in resumed_history)
    assert resumed_summary["counters"]["critic_updates"] == continuous_summary["counters"]["critic_updates"]
    assert [row["critic_updates"] for row in resumed_history] == [
        row["critic_updates"] for row in continuous_history
    ]


def test_failed_atomic_checkpoint_preserves_previous_latest(tmp_path, monkeypatch):
    config = tiny_config(budget=2)
    config["training"]["checkpoint_interval_updates"] = 1
    config["validation"] = {
        "deterministic": False,
        "interval_critic_updates": 2,
    }
    generator, critic = tiny_models(config)
    train_loader, val_loader = tiny_loaders()
    run_dir = tmp_path / "atomic-failure"
    latest = run_dir / "checkpoints/latest.pt"
    latest.parent.mkdir(parents=True)
    previous_content = b"checkpoint-precedent-valide"
    latest.write_bytes(previous_content)

    def failing_save(_payload, temporary):
        Path(temporary).write_bytes(b"ecriture-partielle")
        raise OSError("échec simulé")

    monkeypatch.setattr(torch, "save", failing_save)

    with pytest.raises(OSError, match="simulé"):
        train_wgan_gp(
            generator,
            critic,
            train_loader,
            val_loader,
            config,
            latest.parent,
            artifact_dir=run_dir,
            run_id="atomic-failure",
        )

    assert latest.read_bytes() == previous_content
    assert not (latest.parent / ".latest.pt.tmp").exists()
    summary = json.loads((run_dir / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "failed"


def test_training_records_deterministic_validation_fingerprint(tmp_path):
    config = tiny_config(budget=3)
    config["validation"] = {
        "deterministic": True,
        "seed": 99,
        "samples_per_class": 2,
        "batch_size": 2,
        "interval_critic_updates": 2,
    }
    generator, critic = tiny_models(config)
    train_loader, val_loader = tiny_loaders()
    val_features, val_labels = val_loader.dataset.tensors
    protocol = build_validation_protocol(
        val_features,
        val_labels,
        latent_dim=config["model"]["latent_dim"],
        seed=99,
        samples_per_class=2,
        batch_size=2,
        interval_critic_updates=2,
    )
    run_dir = tmp_path / "deterministic"

    history = train_wgan_gp(
        generator,
        critic,
        train_loader,
        None,
        config,
        run_dir / "checkpoints",
        artifact_dir=run_dir,
        run_id="deterministic",
        validation_protocol=protocol,
    )

    expected_fingerprint = protocol.metadata["fingerprint_sha256"]
    assert [row["critic_updates"] for row in history] == [2, 3]
    assert all(row["validation_protocol_sha256"] == expected_fingerprint for row in history)
    state = torch.load(
        run_dir / "checkpoints/latest.pt", map_location="cpu", weights_only=False,
    )
    assert state["validation_protocol"]["fingerprint_sha256"] == expected_fingerprint

    incompatible_protocol = build_validation_protocol(
        val_features,
        val_labels,
        latent_dim=config["model"]["latent_dim"],
        seed=100,
        samples_per_class=2,
        batch_size=2,
        interval_critic_updates=2,
    )
    resumed_generator, resumed_critic = tiny_models(config)
    resumed_train_loader, _ = tiny_loaders()
    with pytest.raises(ValueError, match="Empreinte.*incompatible"):
        train_wgan_gp(
            resumed_generator,
            resumed_critic,
            resumed_train_loader,
            None,
            config,
            run_dir / "checkpoints",
            resume_from=run_dir / "checkpoints/latest.pt",
            artifact_dir=run_dir,
            run_id="deterministic",
            validation_protocol=incompatible_protocol,
        )


def test_checkpoint_resume_restores_counters(tmp_path):
    config = tiny_config(budget=3)
    _, first_summary, checkpoints = run_tiny(tmp_path, config)
    assert first_summary["counters"]["critic_updates"] == 3
    assert first_summary["counters"]["generator_updates"] == 1

    history, resumed_summary, _ = run_tiny(
        tmp_path, config, resume_from=checkpoints / "latest.pt"
    )
    assert history
    assert resumed_summary["resume"] is True
    assert resumed_summary["counters"]["critic_updates"] == 3
    assert resumed_summary["counters"]["generator_updates"] == 1

    state = torch.load(checkpoints / "latest.pt", map_location="cpu", weights_only=False)
    assert state["critic_updates"] == 3
    assert state["generator_updates"] == 1
    assert state["budget_state"] == {
        "mode": "critic_updates", "critic_updates_budget": 3, "n_critic": 2,
    }
    assert "rng_state" in state


def test_legacy_checkpoint_without_new_counters_remains_readable(tmp_path):
    config = tiny_config(budget=3)
    history, _, checkpoints = run_tiny(tmp_path / "source", config)
    state = torch.load(checkpoints / "latest.pt", map_location="cpu", weights_only=False)
    for key in (
        "critic_updates",
        "generator_updates",
        "critic_examples_processed",
        "generator_examples_processed",
        "examples_processed_known",
        "elapsed_seconds",
        "budget_state",
        "loss_accumulator",
        "training_history",
        "validation_protocol",
    ):
        state.pop(key, None)
    legacy_checkpoint = tmp_path / "legacy.pt"
    torch.save(state, legacy_checkpoint)

    generator, critic = tiny_models(config)
    train_loader, val_loader = tiny_loaders()
    run_dir = tmp_path / "legacy-resume"
    resumed_history = train_wgan_gp(
        generator,
        critic,
        train_loader,
        val_loader,
        config,
        run_dir / "checkpoints",
        resume_from=legacy_checkpoint,
        artifact_dir=run_dir,
        run_id="legacy",
    )
    summary = json.loads((run_dir / "run_summary.json").read_text(encoding="utf-8"))

    assert resumed_history == history
    assert summary["status"] == "completed"
    assert summary["counters"]["critic_updates"] == 3
    assert summary["counters"]["generator_updates"] == 1
    assert summary["counters"]["examples_processed_known"] is False


def test_parameter_count_and_cpu_environment():
    generator, critic = tiny_models(tiny_config(budget=2))
    assert count_trainable_parameters(generator) == sum(p.numel() for p in generator.parameters())
    assert count_trainable_parameters(critic) == sum(p.numel() for p in critic.parameters())
    environment = runtime_environment(torch.device("cpu"))
    assert environment["device"] == "cpu"
    assert environment["gpu_name"] is None


def test_runner_dry_run_and_overwrite_protection(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(tiny_config(budget=None)), encoding="utf-8")
    run_root = tmp_path / "runs"

    run_dir = run_experiment(
        config_path, run_root=run_root, run_name="dry", dry_run=True, device="cpu"
    )
    assert (run_dir / "config_effective.yaml").is_file()
    summary = json.loads((run_dir / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "dry_run"
    assert summary["counters"]["critic_updates"] == 0
    assert not (run_dir / "checkpoints").exists()

    with pytest.raises(FileExistsError):
        run_experiment(
            config_path, run_root=run_root, run_name="dry", dry_run=True, device="cpu"
        )


def test_real_failure_is_recorded(tmp_path):
    config = tiny_config(budget=1)
    generator, critic = tiny_models(config)
    train_loader, _ = tiny_loaders()
    _, empty_val_loader = tiny_loaders(val_rows=2)
    run_dir = tmp_path / "failed"

    with pytest.raises(ValueError, match="validation"):
        train_wgan_gp(
            generator, critic, train_loader, empty_val_loader, config,
            run_dir / "checkpoints", artifact_dir=run_dir, run_id="failed-run",
        )
    summary = json.loads((run_dir / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "failed"
    assert summary["error"]["type"] == "ValueError"
    assert "validation" in summary["error"]["message"]
