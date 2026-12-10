"""Instrumentation légère et sérialisable des entraînements GAN."""
from __future__ import annotations

import json
import platform
import time
import traceback
import uuid
from pathlib import Path
from typing import Any

import torch


def count_trainable_parameters(module: torch.nn.Module) -> int:
    """Retourne le nombre de paramètres dont ``requires_grad`` est actif."""
    return sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)


def synchronize_cuda(device: torch.device) -> None:
    """Synchronise uniquement aux frontières de mesure, jamais à chaque batch."""
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def runtime_environment(device: torch.device) -> dict[str, Any]:
    """Décrit l'environnement ; les mesures CUDA restent nulles sur CPU."""
    cuda_active = device.type == "cuda" and torch.cuda.is_available()
    return {
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "cuda_runtime_version": torch.version.cuda,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if cuda_active else None,
        "cuda_available": bool(torch.cuda.is_available()),
    }


class RunInstrumentation:
    """Écrit atomiquement un ``run_summary.json`` mis à jour pendant le run."""

    def __init__(
        self,
        artifact_dir: str | Path,
        *,
        run_id: str | None,
        config: dict[str, Any],
        generator: torch.nn.Module,
        critic: torch.nn.Module,
        device: torch.device,
        resume: bool,
    ) -> None:
        self.artifact_dir = Path(artifact_dir)
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.artifact_dir / "run_summary.json"
        self.device = device
        self.started_perf = time.perf_counter()
        self.interval_started_perf = self.started_perf
        self.interval_started_examples = 0
        self.intervals: list[dict[str, Any]] = []
        self.summary: dict[str, Any] = {
            "run_id": run_id or uuid.uuid4().hex,
            "status": "started",
            "resume": bool(resume),
            "seed": int(config.get("project", {}).get("seed", 0)),
            "config_effective": config,
            "architecture": {
                "generator": generator.__class__.__name__,
                "critic": critic.__class__.__name__,
                "model": config.get("model", {}),
            },
            "trainable_parameters": {
                "generator": count_trainable_parameters(generator),
                "critic": count_trainable_parameters(critic),
            },
            "environment": runtime_environment(device),
            "counters": {},
            "timing": {},
            "cuda_memory_bytes": {"peak_allocated": None, "peak_reserved": None},
            "latest_metrics": None,
            "log_intervals": self.intervals,
            "error": None,
        }
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(device)
        synchronize_cuda(device)
        self.started_perf = time.perf_counter()
        self.interval_started_perf = self.started_perf
        self.write()

    def write(self) -> None:
        temporary = self.path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(self.summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        temporary.replace(self.path)

    def log_interval(self, counters: dict[str, Any]) -> None:
        synchronize_cuda(self.device)
        now = time.perf_counter()
        total_examples = int(counters["examples_processed_this_run"])
        interval_examples = total_examples - self.interval_started_examples
        seconds = now - self.interval_started_perf
        self.intervals.append(
            {
                "critic_updates": int(counters["critic_updates"]),
                "generator_updates": int(counters["generator_updates"]),
                "seconds": seconds,
                "examples": interval_examples,
                "examples_per_second": interval_examples / seconds if seconds > 0 else None,
            }
        )
        self.interval_started_perf = now
        self.interval_started_examples = total_examples
        self.summary["counters"] = counters
        self.write()

    def finalize(
        self,
        status: str,
        *,
        counters: dict[str, Any],
        latest_metrics: dict[str, Any] | None,
        elapsed_before_resume: float,
        error: BaseException | None = None,
    ) -> None:
        synchronize_cuda(self.device)
        elapsed_this_run = time.perf_counter() - self.started_perf
        self.summary["status"] = status
        self.summary["counters"] = counters
        self.summary["latest_metrics"] = latest_metrics
        self.summary["timing"] = {
            "elapsed_seconds_this_run": elapsed_this_run,
            "elapsed_seconds_total": elapsed_before_resume + elapsed_this_run,
            "examples_per_second_this_run": (
                counters["examples_processed_this_run"] / elapsed_this_run
                if elapsed_this_run > 0 else None
            ),
        }
        if self.device.type == "cuda" and torch.cuda.is_available():
            self.summary["cuda_memory_bytes"] = {
                "peak_allocated": int(torch.cuda.max_memory_allocated(self.device)),
                "peak_reserved": int(torch.cuda.max_memory_reserved(self.device)),
            }
        if error is not None:
            self.summary["error"] = {
                "type": type(error).__name__,
                "message": str(error),
                "traceback": "".join(traceback.format_exception(error)),
            }
        self.write()
