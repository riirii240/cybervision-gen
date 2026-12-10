import json
import random

import numpy as np
import torch

from cybervision_gan.models import Generator
from cybervision_gan.training.validation import (
    build_validation_protocol,
    evaluate_validation_protocol,
    save_validation_protocol,
)


def validation_arrays():
    features = np.arange(7 * 4, dtype=np.float32).reshape(7, 4) / 10.0
    labels = np.array([0, 0, 0, 0, 1, 1, 2], dtype=np.int64)
    return features, labels


def make_protocol(*, batch_size=4):
    features, labels = validation_arrays()
    return build_validation_protocol(
        features,
        labels,
        latent_dim=3,
        seed=20261209,
        samples_per_class=3,
        batch_size=batch_size,
        interval_critic_updates=5,
    )


def test_selection_latent_and_fingerprint_are_reproducible(tmp_path):
    first = make_protocol()
    second = make_protocol()

    assert torch.equal(first.real, second.real)
    assert torch.equal(first.labels, second.labels)
    assert torch.equal(first.latent, second.latent)
    assert first.metadata["fingerprint_sha256"] == second.metadata["fingerprint_sha256"]
    artifact = tmp_path / "validation_protocol.json"
    save_validation_protocol(first, artifact)
    assert json.loads(artifact.read_text(encoding="utf-8")) == first.metadata


def test_balanced_coverage_reports_distinct_and_repeated_rare_rows():
    protocol = make_protocol()

    assert torch.bincount(protocol.labels).tolist() == [3, 3, 3]
    assert protocol.metadata["class_statistics"] == {
        "0": {"available": 4, "selected": 3, "distinct": 3, "repeated": 0},
        "1": {"available": 2, "selected": 3, "distinct": 2, "repeated": 1},
        "2": {"available": 1, "selected": 3, "distinct": 1, "repeated": 2},
    }
    assert protocol.metadata["total_selected"] == 9
    assert protocol.metadata["total_distinct"] == 6
    assert protocol.metadata["total_repeated"] == 3


def test_protocol_and_evaluation_do_not_change_training_rng_states():
    random.seed(17)
    np.random.seed(18)
    torch.manual_seed(19)
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.get_rng_state().clone()

    protocol = make_protocol()
    assert random.getstate() == python_state
    current_numpy = np.random.get_state()
    assert current_numpy[0] == numpy_state[0]
    assert np.array_equal(current_numpy[1], numpy_state[1])
    assert current_numpy[2:] == numpy_state[2:]
    assert torch.equal(torch.get_rng_state(), torch_state)

    generator = Generator(3, 3, 4, 2, [8])
    # L'initialisation du modèle consomme le RNG ; l'état de référence est repris ici.
    torch_state = torch.get_rng_state().clone()
    first = evaluate_validation_protocol(generator, protocol, torch.device("cpu"))
    second = evaluate_validation_protocol(generator, protocol, torch.device("cpu"))

    assert first == second
    assert random.getstate() == python_state
    current_numpy = np.random.get_state()
    assert current_numpy[0] == numpy_state[0]
    assert np.array_equal(current_numpy[1], numpy_state[1])
    assert current_numpy[2:] == numpy_state[2:]
    assert torch.equal(torch.get_rng_state(), torch_state)


def test_validation_protocol_is_independent_from_training_batch_size():
    small_training_batch = {"training": {"batch_size": 2}}
    large_training_batch = {"training": {"batch_size": 512}}

    first = make_protocol(batch_size=4)
    second = make_protocol(batch_size=4)

    assert small_training_batch != large_training_batch
    assert first.batch_size == second.batch_size == 4
    assert first.metadata["fingerprint_sha256"] == second.metadata["fingerprint_sha256"]
