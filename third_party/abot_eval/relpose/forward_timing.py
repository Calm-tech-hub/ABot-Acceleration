"""Forward-only timing helpers for long-pose evaluation adapters."""

from __future__ import annotations

import json
import math
import resource
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Sequence

import torch


_SAMPLES_ATTR = "_relpose_forward_timing_samples"
_INTERVAL_TIMER_ATTR = "_relpose_interval_timer"


def _cfg_get(cfg: Any, key: str, default: Any) -> Any:
    getter = getattr(cfg, "get", None)
    if callable(getter):
        return getter(key, default)
    return getattr(cfg, key, default)


def forward_timing_enabled(cfg: Any) -> bool:
    return bool(_cfg_get(cfg, "measure_forward_fps", False))


def reset_forward_timing(model: Any) -> None:
    setattr(model, _SAMPLES_ATTR, [])
    if hasattr(model, _INTERVAL_TIMER_ATTR):
        delattr(model, _INTERVAL_TIMER_ATTR)


def _synchronize(device: Any) -> None:
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        torch.cuda.synchronize()


def _percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


class ForwardIntervalTimer:
    """CUDA-event timings for frames, or frame-amortized model chunks."""

    def __init__(self, device: Any):
        self.enabled = torch.cuda.is_available() and str(device).startswith("cuda")
        self.intervals: list[tuple[Any, Any, int]] = []

    @contextmanager
    def measure(self, num_frames: int = 1):
        if not self.enabled:
            yield
            return
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        try:
            yield
        finally:
            end.record()
            self.intervals.append((start, end, int(num_frames)))

    def frame_ms(self) -> list[float]:
        values: list[float] = []
        for start, end, num_frames in self.intervals:
            per_frame = float(start.elapsed_time(end)) / num_frames
            values.extend([per_frame] * num_frames)
        return values


def active_interval_timer(model: Any) -> ForwardIntervalTimer | None:
    return getattr(model, _INTERVAL_TIMER_ATTR, None)


def tensor_storage_bytes(value: Any) -> int:
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, (list, tuple)):
        return sum(tensor_storage_bytes(item) for item in value)
    return 0


@contextmanager
def time_forward(
    model: Any,
    cfg: Any,
    *,
    num_frames: int,
    label: str = "forward",
    input_storage_bytes: int = 0,
) -> Iterator[None]:
    """Time one actual model call, excluding adapter preprocessing/postprocessing."""
    if not forward_timing_enabled(cfg):
        yield
        return

    device = _cfg_get(cfg, "device", "cuda")
    _synchronize(device)
    cuda_timing = torch.cuda.is_available() and str(device).startswith("cuda")
    if cuda_timing:
        torch.cuda.reset_peak_memory_stats()
    interval_timer = ForwardIntervalTimer(device)
    setattr(model, _INTERVAL_TIMER_ATTR, interval_timer)
    start = time.perf_counter()
    try:
        yield
    finally:
        _synchronize(device)
        elapsed = time.perf_counter() - start
        frame_ms = interval_timer.frame_ms()
        if hasattr(model, _INTERVAL_TIMER_ATTR):
            delattr(model, _INTERVAL_TIMER_ATTR)
        peak_allocated = torch.cuda.max_memory_allocated() if cuda_timing else 0
        peak_reserved = torch.cuda.max_memory_reserved() if cuda_timing else 0
        host_peak_rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
        samples = getattr(model, _SAMPLES_ATTR, None)
        if samples is None:
            samples = []
            setattr(model, _SAMPLES_ATTR, samples)
        samples.append(
            {
                "label": str(label),
                "num_frames": int(num_frames),
                "seconds": float(elapsed),
                "frame_ms": frame_ms,
                "gpu_peak_allocated_bytes": int(peak_allocated),
                "gpu_peak_reserved_bytes": int(peak_reserved),
                "input_storage_bytes": int(input_storage_bytes),
                "gpu_peak_allocated_excluding_input_bytes": max(
                    int(peak_allocated) - int(input_storage_bytes), 0
                ),
                "host_process_peak_rss_bytes": host_peak_rss,
            }
        )


def materialize_for_forward_timing(
    values: Sequence | Iterator,
    cfg: Any,
    *,
    num_frames: int,
    label: str,
):
    """Preload lazy GPU inputs before timing an iterator-consuming model call."""
    if not forward_timing_enabled(cfg):
        return values
    limit = int(_cfg_get(cfg, "forward_timing_preload_limit", 256) or 0)
    if limit > 0 and int(num_frames) > limit:
        raise ValueError(
            f"{label} forward-only timing needs inputs preloaded outside the timer, "
            f"but num_frames={num_frames} exceeds forward_timing_preload_limit={limit}. "
            "Use --fps-frames at or below this limit."
        )
    return list(values)


def summarize_forward_timing(model: Any, expected_frames: int) -> dict | None:
    samples = list(getattr(model, _SAMPLES_ATTR, []) or [])
    if not samples:
        return None
    total_frames = sum(int(sample["num_frames"]) for sample in samples)
    total_seconds = sum(float(sample["seconds"]) for sample in samples)
    if total_frames != int(expected_frames):
        raise ValueError(
            f"Forward timing frame mismatch: timed={total_frames}, expected={expected_frames}"
        )
    if total_seconds <= 0:
        raise ValueError(f"Invalid forward timing duration: {total_seconds}")
    frame_ms = [value for sample in samples for value in sample.get("frame_ms", [])]
    wall_seconds = total_seconds
    if frame_ms:
        total_seconds = sum(frame_ms) / 1000.0
    result = {
        "num_frames": total_frames,
        "forward_calls": len(samples),
        "forward_seconds": total_seconds,
        "forward_wall_seconds": wall_seconds,
        "avg_forward_ms_per_frame": 1000.0 * total_seconds / total_frames,
        "forward_fps": total_frames / total_seconds,
        "gpu_peak_allocated_bytes": max(
            int(sample.get("gpu_peak_allocated_bytes", 0)) for sample in samples
        ),
        "gpu_peak_reserved_bytes": max(
            int(sample.get("gpu_peak_reserved_bytes", 0)) for sample in samples
        ),
        "input_storage_bytes": max(
            int(sample.get("input_storage_bytes", 0)) for sample in samples
        ),
        "gpu_peak_allocated_excluding_input_bytes": max(
            int(sample.get("gpu_peak_allocated_excluding_input_bytes", 0))
            for sample in samples
        ),
        "host_process_peak_rss_bytes": max(
            int(sample.get("host_process_peak_rss_bytes", 0)) for sample in samples
        ),
        "samples": samples,
    }
    if frame_ms:
        if len(frame_ms) != total_frames:
            raise ValueError(
                f"Interval timing frame mismatch: timed={len(frame_ms)}, expected={total_frames}"
            )
        result.update({
            "latency_p50_ms": _percentile(frame_ms, 0.50),
            "latency_p90_ms": _percentile(frame_ms, 0.90),
            "latency_mean_cuda_ms": sum(frame_ms) / len(frame_ms),
            "frame_ms": frame_ms,
        })
    return result


def save_forward_timing(path: str | Path, summary: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
