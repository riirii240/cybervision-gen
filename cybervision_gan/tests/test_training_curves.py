from pathlib import Path

from matplotlib.axes import Axes

from cybervision_gan.experiments.runner import save_training_curves


def capture_plot_calls(monkeypatch):
    calls = []
    original_plot = Axes.plot

    def spy(axis, x_values, y_values, *args, **kwargs):
        calls.append((list(x_values), list(y_values), kwargs))
        return original_plot(axis, x_values, y_values, *args, **kwargs)

    monkeypatch.setattr(Axes, "plot", spy)
    return calls


def test_training_curves_with_zero_points_do_not_invent_series(tmp_path, monkeypatch):
    calls = capture_plot_calls(monkeypatch)

    output = save_training_curves([], tmp_path, training_history=[], fixed_budget=True)

    assert output.is_file()
    assert calls == []


def test_training_curves_with_one_point_use_visible_markers_and_updates(
    tmp_path, monkeypatch
):
    calls = capture_plot_calls(monkeypatch)
    validation_history = [{
        "epoch": 0.0,
        "critic_updates": 100,
        "val_distribution_distance": 0.2679990977048874,
    }]
    training_history = [{
        "epoch": 0.0,
        "critic_updates": 100,
        "critic_loss": -1.9096281921863556,
        "generator_loss": -0.8875502476235851,
        "gradient_penalty": 0.055548903667368,
    }]

    output = save_training_curves(
        validation_history,
        tmp_path,
        training_history=training_history,
        fixed_budget=True,
    )

    assert output.is_file()
    assert len(calls) == 4
    assert all(x_values == [100.0] for x_values, _, _ in calls)
    assert all(call_kwargs["marker"] == "o" for _, _, call_kwargs in calls)


def test_training_curves_with_multiple_old_points_keep_epoch_axis(
    tmp_path, monkeypatch
):
    calls = capture_plot_calls(monkeypatch)
    old_history = [
        {
            "epoch": 0.0,
            "critic_loss": 1.0,
            "generator_loss": 2.0,
            "gradient_penalty": 3.0,
            "val_distribution_distance": 4.0,
        },
        {
            "epoch": 1.0,
            "critic_loss": 0.5,
            "generator_loss": 1.5,
            "gradient_penalty": 2.5,
            "val_distribution_distance": 3.5,
        },
    ]

    output = save_training_curves(old_history, tmp_path, fixed_budget=False)

    assert output.is_file()
    assert len(calls) == 4
    assert all(x_values == [0.0, 1.0] for x_values, _, _ in calls)
