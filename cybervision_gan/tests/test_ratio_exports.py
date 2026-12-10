import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from cybervision_gan.evaluation.export import (
    DEFAULT_RARE_CLASSES,
    ROUNDING_RULE,
    generate_and_export_ratios,
    sha256_file,
    synthetic_counts_from_train,
)
from cybervision_gan.evaluation.generate import generate_conditioned
from cybervision_gan.experiments.generate_ratios import validate_checkpoint_for_export
from cybervision_gan.models import Generator
from cybervision_data.cvgen_data.scaling import FlowScaler


class FakeScaler:
    def inverse_transform(self, frame, postprocess=False, schema=None):
        output = frame.astype(np.float64) + 10.0
        return output.round() if postprocess else output


def test_ratio_counts_use_train_only_and_explicit_half_up_rounding():
    labels = ["Bot"] * 3 + ["PortScan"] * 2 + ["DoS Slowhttptest"]
    real, synthetic = synthetic_counts_from_train(labels, DEFAULT_RARE_CLASSES, 0.5)
    assert real == {"Bot": 3, "PortScan": 2, "DoS Slowhttptest": 1}
    assert synthetic == {"Bot": 2, "PortScan": 1, "DoS Slowhttptest": 1}
    assert ROUNDING_RULE == "half_up: floor(ratio * effectif_train + 0.5)"
    with pytest.raises(ValueError, match="absentes du train"):
        synthetic_counts_from_train(["Bot"], DEFAULT_RARE_CLASSES, 1)


def test_real_p1_scaler_inverse_transform_preserves_feature_order():
    root = Path(__file__).parents[2]
    artifacts = root / "cybervision_data/artifacts"
    layout = json.loads((artifacts / "matrix_layout.json").read_text(encoding="utf-8"))
    scaler = FlowScaler.from_json(str(artifacts / "scaler.json"))
    scaled = pd.DataFrame(np.zeros((2, 63), dtype=np.float32), columns=layout["features"])
    raw = scaler.inverse_transform(scaled, postprocess=False)
    round_trip = scaler.transform(raw)
    assert list(raw.columns) == layout["features"]
    np.testing.assert_allclose(round_trip.to_numpy(), scaled.to_numpy(), atol=1e-6)


def test_seeded_generation_is_reproducible_without_changing_global_rng():
    torch.manual_seed(12)
    generator = Generator(4, 3, 63, 2, [8])
    state = torch.get_rng_state().clone()
    first = generate_conditioned(generator, 1, 5, 4, "cpu", 2, seed=99)
    assert torch.equal(torch.get_rng_state(), state)
    second = generate_conditioned(generator, 1, 5, 4, "cpu", 2, seed=99)
    assert torch.equal(torch.get_rng_state(), state)
    np.testing.assert_array_equal(first, second)


def test_export_checkpoint_must_match_config_and_final_validation():
    config = {
        "project": {"seed": 42},
        "model": {"n_features": 63},
        "training": {"critic_updates_budget": 10000, "lr_g": 1e-4},
        "validation": {"seed": 20261209},
    }
    state = {
        "config": json.loads(json.dumps(config)),
        "critic_updates": 10000,
        "history": [{
            "critic_updates": 10000,
            "val_distribution_distance": 0.25,
        }],
    }
    assert validate_checkpoint_for_export(state, config) == (10000, 0.25)

    wrong_budget = json.loads(json.dumps(state))
    wrong_budget["critic_updates"] = 9000
    with pytest.raises(ValueError, match="budget critique final"):
        validate_checkpoint_for_export(wrong_budget, config)

    wrong_protocol = json.loads(json.dumps(state))
    wrong_protocol["config"]["validation"]["seed"] += 1
    with pytest.raises(ValueError, match="section validation"):
        validate_checkpoint_for_export(wrong_protocol, config)

    no_final_validation = json.loads(json.dumps(state))
    no_final_validation["history"] = []
    with pytest.raises(ValueError, match="distance de validation"):
        validate_checkpoint_for_export(no_final_validation, config)


def _export(tmp_path, output_name):
    features = [f"feature_{index}" for index in range(63)]
    encoding = {"Bot": 0, "PortScan": 1, "DoS Slowhttptest": 2}
    labels = ["Bot"] * 3 + ["PortScan"] * 2 + ["DoS Slowhttptest"]
    torch.manual_seed(123)
    generator = Generator(4, 3, 63, 2, [8])
    checkpoint = tmp_path / "selected.pt"
    if not checkpoint.exists():
        checkpoint.write_bytes(b"checkpoint-test-controle")
    config = {
        "project": {"name": "calibration-test", "seed": 42},
        "model": {"latent_dim": 4, "n_features": 63, "n_classes": 3},
    }
    outputs = generate_and_export_ratios(
        generator=generator,
        train_labels=labels,
        ratios=[0.5, 1, 2],
        rare_classes=list(DEFAULT_RARE_CLASSES),
        features=features,
        label_to_index=encoding,
        scaler=FakeScaler(),
        feature_schema={"features": []},
        checkpoint_path=checkpoint,
        config=config,
        training_seed=42,
        generation_seed=1234,
        output_root=tmp_path / output_name,
        latent_dim=4,
        device="cpu",
        batch_size=2,
    )
    return outputs, checkpoint, features


def test_exports_are_reproducible_inverse_transformed_and_without_padding(tmp_path):
    first_outputs, checkpoint, features = _export(tmp_path, "first")
    second_outputs, _, _ = _export(tmp_path, "second")
    expected_rows = [4, 6, 12]
    for first_dir, second_dir, row_count in zip(first_outputs, second_outputs, expected_rows):
        scaled = pd.read_parquet(first_dir / "synthetic_scaled.parquet")
        raw = pd.read_parquet(first_dir / "synthetic_raw.parquet")
        postprocessed = pd.read_parquet(first_dir / "synthetic_postprocessed.parquet")
        repeated = pd.read_parquet(second_dir / "synthetic_scaled.parquet")
        assert len(scaled) == row_count
        assert list(scaled.columns) == features + ["label", "label_index"]
        assert scaled.shape[1] == 65
        assert not any("padding" in column.lower() for column in scaled.columns)
        pd.testing.assert_frame_equal(scaled, repeated)
        np.testing.assert_allclose(
            raw[features].to_numpy(), scaled[features].to_numpy() + 10.0,
        )
        np.testing.assert_allclose(
            postprocessed[features].to_numpy(), np.round(raw[features].to_numpy()),
        )
        provenance = json.loads((first_dir / "provenance.json").read_text(encoding="utf-8"))
        assert provenance["generator_training_seed"] == 42
        assert provenance["generation_seed"] == 1234
        assert provenance["checkpoint_sha256"] == sha256_file(checkpoint)
        assert provenance["features"] == features
        assert provenance["padding_in_tabular_exports"] is False
        assert sum(provenance["synthetic_counts"].values()) == row_count

    with pytest.raises(FileExistsError, match="Refus d'écraser"):
        _export(tmp_path, "first")
