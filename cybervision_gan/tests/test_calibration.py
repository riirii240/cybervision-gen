import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from cybervision_gan.experiments.calibration import (
    CALIBRATIONS,
    RUN_NAMES,
    collect_calibrations,
)
from cybervision_gan.experiments.runner import (
    build_models,
    load_yaml,
    run_experiment,
    validate_config,
)
from cybervision_gan.training.gradient_penalty import gradient_penalty
from cybervision_gan.training.instrumentation import count_trainable_parameters
from cybervision_gan.training.train import load_checkpoint
from cybervision_gan.training.validation import (
    build_validation_protocol,
    evaluate_validation_protocol,
)


EXPECTED_PARAMETERS = {
    "C0": (470_687, 443_745),
    "C1": (470_687, 443_745),
    "C2": (137_247, 123_745),
}


def _differences(left, right, prefix=""):
    if isinstance(left, dict) and isinstance(right, dict):
        output = set()
        for key in left.keys() | right.keys():
            path = f"{prefix}.{key}" if prefix else key
            if key not in left or key not in right:
                output.add(path)
            else:
                output |= _differences(left[key], right[key], path)
        return output
    return set() if left == right else {prefix}


@pytest.fixture(scope="module")
def calibration_configs():
    return {name: load_yaml(path) for name, path in CALIBRATIONS.items()}


def test_calibration_configs_load_and_validate(calibration_configs):
    for config in calibration_configs.values():
        validate_config(config)
        assert config["model"]["n_features"] == 63
        assert config["model"]["n_classes"] == 11
        assert config["training"]["critic_updates_budget"] == 10_000
        assert config["training"]["loss_log_interval_updates"] == 100
        assert config["training"]["checkpoint_interval_updates"] == 1_000
        assert config["validation"]["interval_critic_updates"] == 1_000


def test_only_authorized_factors_differ(calibration_configs):
    c0, c1, c2 = (calibration_configs[name] for name in ("C0", "C1", "C2"))
    assert _differences(c0, c1) == {
        "project.name", "training.lr_g", "training.lr_c",
    }
    assert _differences(c0, c2) == {
        "project.name", "model.generator_hidden_dims", "model.critic_hidden_dims",
    }
    assert c1["training"]["lr_g"] == c1["training"]["lr_c"] == 5e-5


@pytest.mark.parametrize("name", ["C0", "C1", "C2"])
def test_models_dimensions_parameters_checkpoint_and_validation(
    name, calibration_configs, tmp_path,
):
    config = calibration_configs[name]
    generator, critic = build_models(config)
    noise = torch.randn(4, 128)
    labels = torch.tensor([0, 1, 2, 10])
    generated = generator(noise, labels)
    assert generated.shape == (4, 63)
    assert critic(generated, labels).shape == (4,)
    assert count_trainable_parameters(generator) == EXPECTED_PARAMETERS[name][0]
    assert count_trainable_parameters(critic) == EXPECTED_PARAMETERS[name][1]
    penalty = gradient_penalty(critic, torch.randn(4, 63), generated.detach(), labels)
    assert torch.isfinite(penalty)
    with pytest.raises(ValueError, match="63"):
        critic(torch.randn(4, 64), labels)

    checkpoint = tmp_path / f"{name}.pt"
    torch.save({"generator": generator.state_dict(), "critic": critic.state_dict()}, checkpoint)
    restored_generator, restored_critic = build_models(config)
    load_checkpoint(checkpoint, restored_generator, restored_critic)
    for expected, restored in zip(generator.parameters(), restored_generator.parameters()):
        assert torch.equal(expected, restored)

    validation_features = np.zeros((22, 63), dtype=np.float32)
    validation_labels = np.repeat(np.arange(11, dtype=np.int64), 2)
    protocol = build_validation_protocol(
        validation_features,
        validation_labels,
        latent_dim=128,
        seed=20261209,
        samples_per_class=1,
        batch_size=11,
        interval_critic_updates=1000,
    )
    assert np.isfinite(
        evaluate_validation_protocol(restored_generator, protocol, torch.device("cpu"))
    )


@pytest.mark.parametrize("name", ["C0", "C1", "C2"])
def test_runner_dry_run_compatibility(name, calibration_configs, tmp_path):
    run_dir = run_experiment(
        CALIBRATIONS[name],
        run_root=tmp_path,
        run_name=name.lower(),
        device="cpu",
        dry_run=True,
    )
    summary = json.loads((run_dir / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "dry_run"
    assert summary["trainable_parameters"]["generator"] == EXPECTED_PARAMETERS[name][0]
    assert summary["trainable_parameters"]["critic"] == EXPECTED_PARAMETERS[name][1]
    expected_config = dict(calibration_configs[name])
    expected_config["device"] = "cpu"
    assert summary["config_effective"] == expected_config


def test_historical_configuration_is_not_one_of_the_calibration_files():
    historical = Path(__file__).parents[1] / "configs/model_a.yaml"
    assert historical not in CALIBRATIONS.values()


@pytest.mark.parametrize("name", ["C0", "C1", "C2"])
def test_controlled_cpu_smoke_uses_no_reserved_test_data(
    name, calibration_configs, tmp_path,
):
    config = json.loads(json.dumps(calibration_configs[name]))
    processed = tmp_path / "processed"
    artifacts = tmp_path / "artifacts"
    processed.mkdir()
    artifacts.mkdir()
    features = [f"feature_{index}" for index in range(63)]
    labels = [f"class_{index}" for index in range(11)]
    rng = np.random.default_rng(42)
    for split, repetitions in (("train", 2), ("val", 1)):
        frame = pd.DataFrame(
            rng.uniform(-1, 1, size=(11 * repetitions, 63)).astype(np.float32),
            columns=features,
        )
        frame["label"] = np.repeat(labels, repetitions)
        frame.to_parquet(processed / f"{split}_scaled.parquet", index=False)
    (artifacts / "matrix_layout.json").write_text(
        json.dumps({"features": features}), encoding="utf-8",
    )
    (artifacts / "label_encoding.json").write_text(
        json.dumps({label: index for index, label in enumerate(labels)}), encoding="utf-8",
    )
    config["paths"] = {
        "processed_dir": str(processed),
        "artifacts_dir": str(artifacts),
    }
    config["training"].update({
        "batch_size": 11,
        "num_workers": 0,
        "critic_updates_budget": 1,
        "loss_log_interval_updates": 1,
        "log_interval_updates": 1,
        "checkpoint_interval_updates": 1,
    })
    config["validation"].update({
        "samples_per_class": 1,
        "batch_size": 11,
        "interval_critic_updates": 1,
    })
    config_path = tmp_path / f"{name}.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    run_dir = run_experiment(
        config_path,
        run_root=tmp_path / "runs",
        run_name=name.lower(),
        device="cpu",
    )
    summary = json.loads((run_dir / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "completed"
    assert summary["counters"]["critic_updates"] == 1
    assert summary["counters"]["generator_updates"] == 0
    assert not (processed / "test_scaled.parquet").exists()


def test_collection_selects_only_completed_final_budget(tmp_path):
    distances = {"C0": [0.5, 0.4], "C1": [0.6, 0.3], "C2": [0.45, 0.35]}
    for name in CALIBRATIONS:
        run_dir = tmp_path / RUN_NAMES[name]
        checkpoints = run_dir / "checkpoints"
        checkpoints.mkdir(parents=True)
        config = load_yaml(CALIBRATIONS[name])
        (run_dir / "config_effective.yaml").write_text(
            yaml.safe_dump(config, sort_keys=False), encoding="utf-8",
        )
        (run_dir / "run_summary.json").write_text(
            json.dumps({
                "status": "completed",
                "counters": {"critic_updates": 10000, "generator_updates": 2000},
                "timing": {"elapsed_seconds_total": 1.0, "examples_per_second_this_run": 2.0},
                "cuda_memory_bytes": {"peak_allocated": 3, "peak_reserved": 4},
                "trainable_parameters": {"generator": 5, "critic": 6},
            }),
            encoding="utf-8",
        )
        rows = [
            {"critic_updates": update, "val_distribution_distance": distance}
            for update, distance in zip((1000, 10000), distances[name])
        ]
        (checkpoints / "metrics.json").write_text(json.dumps(rows), encoding="utf-8")
        (checkpoints / "training_metrics.json").write_text(
            json.dumps([{
                "critic_updates": 10000,
                "critic_loss": 1.0,
                "generator_loss": 2.0,
                "gradient_penalty": 3.0,
            }]),
            encoding="utf-8",
        )

    output = tmp_path / "comparison.csv"
    frame = collect_calibrations(tmp_path, output)
    selected = frame.loc[frame["selected_by_final_validation"], "configuration"].tolist()
    assert selected == ["C1"]
    assert output.is_file()
    assert (tmp_path / "calibration_curves.png").is_file()

    c2_config_path = tmp_path / RUN_NAMES["C2"] / "config_effective.yaml"
    original_c2 = load_yaml(c2_config_path)
    mixed_budget = json.loads(json.dumps(original_c2))
    mixed_budget["training"]["critic_updates_budget"] = 9000
    c2_config_path.write_text(
        yaml.safe_dump(mixed_budget, sort_keys=False), encoding="utf-8",
    )
    with pytest.raises(ValueError, match="budgets critique"):
        collect_calibrations(tmp_path, output)

    mixed_protocol = json.loads(json.dumps(original_c2))
    mixed_protocol["validation"]["seed"] += 1
    c2_config_path.write_text(
        yaml.safe_dump(mixed_protocol, sort_keys=False), encoding="utf-8",
    )
    with pytest.raises(ValueError, match="protocoles de validation"):
        collect_calibrations(tmp_path, output)
