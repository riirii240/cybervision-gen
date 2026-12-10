"""Orchestration légère et collecte des trois calibrations MLP de P2."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from cybervision_gan.experiments.runner import PROJECT_ROOT, run_experiment


CALIBRATIONS = {
    "C0": PROJECT_ROOT / "cybervision_gan/configs/model_a_calibration_reference.yaml",
    "C1": PROJECT_ROOT / "cybervision_gan/configs/model_a_calibration_lr_5e5.yaml",
    "C2": PROJECT_ROOT / "cybervision_gan/configs/model_a_calibration_small.yaml",
}
RUN_NAMES = {name: f"calibration_{name.lower()}" for name in CALIBRATIONS}


def run_calibrations(
    run_root: str | Path,
    *,
    device: str,
    critic_updates: int | None = None,
) -> dict[str, Path]:
    """Lance séquentiellement les trois configurations via le runner existant."""
    outputs = {}
    for name, config_path in CALIBRATIONS.items():
        outputs[name] = run_experiment(
            config_path,
            run_root=run_root,
            run_name=RUN_NAMES[name],
            critic_updates=critic_updates,
            device=device,
        )
    return outputs


def _read_json(path: Path, default: Any) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def _run_row(name: str, run_dir: Path) -> dict[str, Any]:
    summary = _read_json(run_dir / "run_summary.json", {})
    metrics = _read_json(run_dir / "checkpoints/metrics.json", [])
    config_path = run_dir / "config_effective.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
    finite_metrics = [
        row for row in metrics
        if row.get("val_distribution_distance") is not None
        and np.isfinite(float(row["val_distribution_distance"]))
    ]
    final = finite_metrics[-1] if finite_metrics else {}
    best = min(
        finite_metrics,
        key=lambda row: float(row["val_distribution_distance"]),
        default={},
    )
    counters = summary.get("counters", {})
    timing = summary.get("timing") or {}
    memory = summary.get("cuda_memory_bytes") or {}
    parameters = summary.get("trainable_parameters") or {}
    expected_budget = config.get("training", {}).get("critic_updates_budget")
    completed_budget = (
        summary.get("status") == "completed"
        and expected_budget is not None
        and counters.get("critic_updates") == expected_budget
        and final.get("critic_updates") == expected_budget
    )
    return {
        "configuration": name,
        "run_directory": str(run_dir),
        "status": summary.get("status"),
        "expected_critic_updates": expected_budget,
        "critic_updates": counters.get("critic_updates"),
        "generator_updates": counters.get("generator_updates"),
        "final_validation_distance": final.get("val_distribution_distance"),
        "best_validation_distance": best.get("val_distribution_distance"),
        "best_validation_update": best.get("critic_updates"),
        "elapsed_seconds": timing.get("elapsed_seconds_total"),
        "examples_per_second": timing.get("examples_per_second_this_run"),
        "peak_cuda_allocated_bytes": memory.get("peak_allocated"),
        "peak_cuda_reserved_bytes": memory.get("peak_reserved"),
        "generator_parameters": parameters.get("generator"),
        "critic_parameters": parameters.get("critic"),
        "eligible_for_selection": completed_budget,
        "selected_by_final_validation": False,
        "curves": str(run_dir / "figures/training_curves.png"),
    }


def save_comparison_curves(run_dirs: dict[str, Path], output: str | Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(11, 8))
    series = (
        ("critic_loss", "checkpoints/training_metrics.json"),
        ("generator_loss", "checkpoints/training_metrics.json"),
        ("gradient_penalty", "checkpoints/training_metrics.json"),
        ("val_distribution_distance", "checkpoints/metrics.json"),
    )
    for axis, (metric, relative_path) in zip(axes.flat, series):
        plotted = False
        for name, run_dir in run_dirs.items():
            rows = _read_json(run_dir / relative_path, [])
            points = [
                (row.get("critic_updates"), row.get(metric)) for row in rows
                if row.get("critic_updates") is not None and row.get(metric) is not None
                and np.isfinite(float(row["critic_updates"]))
                and np.isfinite(float(row[metric]))
            ]
            if points:
                x_values, y_values = zip(*points)
                axis.plot(x_values, y_values, marker="o", label=name)
                plotted = True
        if not plotted:
            axis.text(0.5, 0.5, "Aucune métrique disponible", ha="center", va="center", transform=axis.transAxes)
        axis.set_title(metric)
        axis.set_xlabel("Updates critique")
        axis.grid(alpha=0.3)
        if plotted:
            axis.legend()
    figure.tight_layout()
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=160)
    plt.close(figure)
    return destination


def collect_calibrations(run_root: str | Path, output_csv: str | Path) -> pd.DataFrame:
    run_root = Path(run_root)
    run_dirs = {name: run_root / RUN_NAMES[name] for name in CALIBRATIONS}
    effective_configs = {}
    for name, run_dir in run_dirs.items():
        config_path = run_dir / "config_effective.yaml"
        if config_path.is_file():
            effective_configs[name] = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    budgets = {
        config.get("training", {}).get("critic_updates_budget")
        for config in effective_configs.values()
    }
    protocols = {
        json.dumps(config.get("validation", {}), sort_keys=True)
        for config in effective_configs.values()
    }
    if len(budgets) > 1:
        raise ValueError("Comparaison refusée : les budgets critique sont différents.")
    if len(protocols) > 1:
        raise ValueError("Comparaison refusée : les protocoles de validation sont différents.")
    rows = [_run_row(name, path) for name, path in run_dirs.items()]
    frame = pd.DataFrame(rows)
    eligible = frame[
        frame["eligible_for_selection"]
        & pd.to_numeric(frame["final_validation_distance"], errors="coerce").notna()
    ]
    if not eligible.empty:
        best_index = pd.to_numeric(
            eligible["final_validation_distance"], errors="coerce"
        ).idxmin()
        frame.loc[best_index, "selected_by_final_validation"] = True
    destination = Path(output_csv)
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination, index=False)
    save_comparison_curves(run_dirs, destination.with_name("calibration_curves.png"))
    return frame


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("--run-root", required=True)
    run_parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    run_parser.add_argument("--critic-updates", type=int)
    collect_parser = subparsers.add_parser("collect")
    collect_parser.add_argument("--run-root", required=True)
    collect_parser.add_argument("--output", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "run":
        for name, path in run_calibrations(
            args.run_root, device=args.device, critic_updates=args.critic_updates,
        ).items():
            print(name, path)
    else:
        print(collect_calibrations(args.run_root, args.output).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
