import random

import numpy as np
import pytest
import torch

from cybervision_gan.training.train import _restore_rng_state, _rng_state


def torch_load(path, *, map_location):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:  # PyTorch < 2.6
        return torch.load(path, map_location=map_location)


def test_restore_reproduces_python_numpy_and_cpu_torch_sequences():
    random.seed(101)
    np.random.seed(202)
    torch.manual_seed(303)
    state = _rng_state()

    expected_python = [random.random() for _ in range(3)]
    expected_numpy = np.random.random(3)
    expected_torch = torch.rand(3)

    random.seed(404)
    np.random.seed(505)
    torch.manual_seed(606)
    _restore_rng_state(state)

    assert [random.random() for _ in range(3)] == expected_python
    assert np.array_equal(np.random.random(3), expected_numpy)
    assert torch.equal(torch.rand(3), expected_torch)


def test_restore_preserves_cpu_rng_state_dtype_and_contents():
    torch.manual_seed(707)
    state = _rng_state()
    original = state["torch"].clone()

    _restore_rng_state(state)

    assert state["torch"].dtype == torch.uint8
    assert state["torch"].device.type == "cpu"
    assert torch.equal(state["torch"], original)


def test_serialized_existing_rng_state_format_remains_compatible(tmp_path):
    random.seed(808)
    np.random.seed(909)
    torch.manual_seed(1001)
    saved_state = _rng_state()
    checkpoint = tmp_path / "existing_checkpoint.pt"
    torch.save({"rng_state": saved_state}, checkpoint)

    expected = torch.rand(4)
    torch.manual_seed(2002)
    loaded = torch_load(checkpoint, map_location="cpu")
    _restore_rng_state(loaded["rng_state"])

    assert set(loaded["rng_state"]) == {"python", "numpy", "torch", "cuda"}
    assert loaded["rng_state"]["torch"].dtype == torch.uint8
    assert torch.equal(torch.rand(4), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA indisponible")
def test_cpu_rng_state_loaded_on_cuda_is_restored(tmp_path):
    torch.manual_seed(1101)
    checkpoint = tmp_path / "rng_state_cuda_map.pt"
    torch.save({"rng_state": _rng_state()}, checkpoint)
    expected = torch.rand(4)

    torch.manual_seed(2202)
    loaded = torch_load(checkpoint, map_location="cuda")
    assert loaded["rng_state"]["torch"].device.type == "cuda"
    assert loaded["rng_state"]["torch"].dtype == torch.uint8

    _restore_rng_state(loaded["rng_state"])

    assert torch.equal(torch.rand(4), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA indisponible")
def test_cuda_rng_states_loaded_on_cuda_are_restored(tmp_path):
    torch.cuda.manual_seed_all(3303)
    checkpoint = tmp_path / "cuda_rng_states.pt"
    torch.save({"rng_state": _rng_state()}, checkpoint)
    expected = [
        torch.rand(4, device=f"cuda:{device_index}").cpu()
        for device_index in range(torch.cuda.device_count())
    ]

    torch.cuda.manual_seed_all(4404)
    loaded = torch_load(checkpoint, map_location="cuda")
    assert all(
        rng_state.device.type == "cuda"
        for rng_state in loaded["rng_state"]["cuda"]
    )

    _restore_rng_state(loaded["rng_state"])

    actual = [
        torch.rand(4, device=f"cuda:{device_index}").cpu()
        for device_index in range(torch.cuda.device_count())
    ]
    assert all(torch.equal(left, right) for left, right in zip(actual, expected))
