# Copyright (C) 2026 YIQISOFT
# SPDX-License-Identifier: Apache-2.0

"""Job runtime helpers: config parsing, JSON output and live progress."""

from __future__ import annotations

import json
import math
import os
import threading
import time
from collections.abc import Callable, Mapping
from typing import Any

from .s3 import publish_file


def read_config(raw: str = "") -> dict[str, Any]:
    """Read the job's flat training config.

    `CONFIG_JSON` may hold inline JSON or a path to a JSON file (the KFP step
    accepts both). Missing/empty config is an empty dict, never an error: the
    trainer applies its own defaults.
    """
    value = (raw or os.environ.get("CONFIG_JSON", "") or "").strip()
    if not value:
        return {}
    if os.path.exists(value):
        with open(value, encoding="utf-8") as fh:
            data = json.load(fh)
    else:
        data = json.loads(value)
    if not isinstance(data, dict):
        raise ValueError("CONFIG_JSON must decode to a JSON object")
    return data


def _json_safe(value: Any) -> Any:
    """_json_safe marks non-finite measurements null while preserving their rows.

    Frameworks may temporarily report NaN or Infinity during validation. Strict
    JSON consumers reject those Python-specific tokens, so unavailable numeric
    values cross the artifact boundary as null instead of invalidating a document.
    """
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def write_json(path: str, data: Any) -> None:
    """write_json serializes one trainer artifact as deterministic strict JSON."""
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(_json_safe(data), fh, indent=2, sort_keys=True, allow_nan=False)


# ---------------------------------------------------------------------------
# Native thread sizing — MUST run before the ML framework is imported
# ---------------------------------------------------------------------------
def _read_sysfs(path: str) -> str:
    """Read a small sysfs/procfs file, returning an empty string when absent.

    Container runtimes mount either cgroup v1 or v2 layouts, so every lookup
    has to tolerate a missing file instead of raising.
    """
    try:
        with open(path, encoding="utf-8") as fh:
            return fh.read().strip()
    except OSError:
        return ""


def cgroup_cpu_quota(cgroup_root: str = "/sys/fs/cgroup") -> int | None:
    """Report the CPU-core quota imposed by the cgroup bandwidth controller.

    cgroup v2 exposes ``cpu.max`` as ``"<quota> <period>"`` in microseconds, or
    the literal ``max`` token when no bandwidth limit is set. cgroup v1 stores
    the pair as ``cpu/cpu.cfs_quota_us`` and ``cpu/cpu.cfs_period_us`` with a
    ``-1`` quota meaning unlimited. The value is rounded up because a 2.5-core
    quota still schedules three partially usable cores. A ``None`` result means
    "no bandwidth limit", never "one core", so callers fall through to the
    host and cpuset counts instead of silently shrinking the thread pool.
    """
    v2 = _read_sysfs(os.path.join(cgroup_root, "cpu.max"))
    if v2:
        quota_token, _, period_token = v2.partition(" ")
        if quota_token != "max":
            try:
                quota = float(quota_token)
                period = float(period_token) or 100000.0
                if quota > 0 and period > 0:
                    return max(1, math.ceil(quota / period))
            except ValueError:
                pass
        return None
    quota_raw = _read_sysfs(os.path.join(cgroup_root, "cpu", "cpu.cfs_quota_us"))
    period_raw = _read_sysfs(os.path.join(cgroup_root, "cpu", "cpu.cfs_period_us"))
    if quota_raw and period_raw:
        try:
            quota = int(quota_raw)
            period = int(period_raw)
            if quota > 0 and period > 0:
                return max(1, math.ceil(quota / period))
        except ValueError:
            pass
    return None


def _parse_cpu_list(text: str) -> int | None:
    """Count CPUs in a cpuset list such as ``0-3,5,8-9``; None when unparsable."""
    count = 0
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            low, _, high = part.partition("-")
            try:
                count += int(high) - int(low) + 1
            except ValueError:
                return None
        else:
            try:
                count += 1
            except ValueError:
                return None
    return count or None


def cpuset_cpu_count(cgroup_root: str = "/sys/fs/cgroup") -> int | None:
    """Report the CPUs granted through the cgroup cpuset controller.

    v2 exposes the delegation-safe resolved view in ``cpuset.cpus.effective``;
    v1 uses ``cpuset/cpuset.cpus``. An empty result means no cpuset constraint
    is visible, so an unconstrained container is never mistaken for a
    zero-CPU container.
    """
    for relative in ("cpuset.cpus.effective", os.path.join("cpuset", "cpuset.cpus")):
        text = _read_sysfs(os.path.join(cgroup_root, relative))
        if text:
            return _parse_cpu_list(text)
    return None


def available_cpu_threads(
    cgroup_root: str = "/sys/fs/cgroup",
    *,
    host_count: int | None = None,
) -> int:
    """Derive the native thread-pool size for the current container.

    The answer is the tightest of the host CPU count, the cgroup bandwidth
    quota and the cpuset affinity, floored at one so a misdetected cgroup can
    never produce a zero-thread pool.
    """
    candidates = [int(host_count or os.cpu_count() or 1)]
    quota = cgroup_cpu_quota(cgroup_root)
    if quota:
        candidates.append(quota)
    cpuset = cpuset_cpu_count(cgroup_root)
    if cpuset:
        candidates.append(cpuset)
    return max(1, min(candidates))


def configure_native_threads(
    cgroup_root: str = "/sys/fs/cgroup",
    *,
    env: dict[str, str] | None = None,
) -> int:
    """Size OMP/MKL thread pools before a native ML framework is imported.

    PaddlePaddle reads ``OMP_NUM_THREADS`` exactly once at ``import paddle``
    and defaults an UNSET variable to a single thread (its
    ``paddle/base/__init__.py`` reads ``os.getenv("OMP_NUM_THREADS", "1")``),
    so CPU jobs silently run single-threaded unless the variable exists first;
    PyTorch and every MKL/OpenMP engine honour the same variables. An explicit
    operator-provided ``OMP_NUM_THREADS`` always wins, and ``MKL_NUM_THREADS``
    is only back-filled when missing, so site-level tuning is never silently
    overwritten. Returns the effective thread count.
    """
    environ = os.environ if env is None else env
    explicit = environ.get("OMP_NUM_THREADS", "").strip()
    if explicit:
        try:
            threads = max(1, int(explicit))
        except ValueError:
            threads = available_cpu_threads(cgroup_root, host_count=os.cpu_count())
    else:
        threads = available_cpu_threads(cgroup_root)
        environ["OMP_NUM_THREADS"] = str(threads)
    environ.setdefault("MKL_NUM_THREADS", str(threads))
    return threads


#: TRAINING_METRICS_SCHEMA identifies the versioned final trainer-metrics document.
TRAINING_METRICS_SCHEMA = "nf.training-metrics/1"


def validate_training_metrics(document: Any) -> list[str]:
    """validate_training_metrics checks the portable final-metrics contract.

    Task-specific metric keys remain open. The schema and a finite, positive
    wall-clock training duration are mandatory so every trainer provides the
    same lifecycle observability regardless of its framework.
    """
    if not isinstance(document, dict):
        return ["document must be a JSON object"]
    errors: list[str] = []
    if document.get("schema") != TRAINING_METRICS_SCHEMA:
        errors.append(f"schema must be {TRAINING_METRICS_SCHEMA}")
    value = document.get("train_time_s")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        errors.append("train_time_s must be a JSON number")
    elif not math.isfinite(value) or value <= 0:
        errors.append("train_time_s must be finite and greater than zero")
    return errors


def build_training_metrics(
    metrics: Mapping[str, Any], *, train_time_s: float,
) -> dict[str, Any]:
    """build_training_metrics returns a validated final-metrics document.

    Contract-owned values override same-named custom keys, and the caller's
    mapping is never mutated. Invalid durations fail inside the trainer before
    it can accidentally publish an apparently conformant artifact.
    """
    document = {
        **dict(metrics),
        "schema": TRAINING_METRICS_SCHEMA,
        "train_time_s": train_time_s,
    }
    errors = validate_training_metrics(document)
    if errors:
        raise ValueError("invalid training metrics: " + "; ".join(errors))
    return document


class Progress:
    """Live progress reporter (`progress.json`, polled by the NF worker)."""

    def __init__(self, output_uri: str, total_epochs: int):
        self.output_uri = output_uri
        self.total = max(1, int(total_epochs))
        self.started = time.time()
        self.history: list[dict[str, Any]] = []
        # Blocking-engine trainers pump progress from a watchdog thread while
        # the main thread runs training; serialise the read-modify-write of
        # history and the S3 uploads so the two writers never interleave.
        # Reentrant because log() appends a row and then calls write().
        self._lock = threading.RLock()

    def write(self, epoch: int, metrics: dict[str, Any], key: str = "progress.json") -> None:
        with self._lock:
            payload = {
                "current_epoch": int(epoch),
                "total_epochs": self.total,
                "progress_pct": int(min(99, epoch * 100 / self.total)),
                "elapsed_s": round(time.time() - self.started, 1),
                **{k: v for k, v in metrics.items() if isinstance(v, (int, float, str))},
                "history": self.history,
            }
            local = "/tmp/progress.json"
            write_json(local, payload)
            if self.output_uri:
                try:
                    publish_file(local, self.output_uri, key)
                except Exception as e:  # noqa: BLE001
                    print(f"[progress] upload failed (non-fatal): {e}", flush=True)

    def log(self, epoch: int, metrics: dict[str, Any]) -> None:
        with self._lock:
            self.history.append({"epoch": int(epoch), **{
                k: (round(v, 6) if isinstance(v, float) else v) for k, v in metrics.items()
            }})
            self.write(epoch, metrics)


class ProgressWatchdog:
    """Background progress pumper for engines that block without callbacks.

    PaddleX's repo-API ``train()`` runs the whole epoch loop inside a child
    process and exposes no Python hook, so the trainer cannot publish
    progress.json from its own loop. A daemon thread instead calls the
    caller-supplied *probe* on a fixed cadence; the probe reads the engine's
    local output files and returns ``(current_epoch, scalar_metrics)``.

    Epoch boundaries append one ``history`` row (the per-epoch curve contract
    the NF worker reads) and upload immediately regardless of the throttle;
    intermediate ticks are upload-throttled. Every failure inside the thread
    is contained by design — an observability defect must never kill training.
    """

    def __init__(
        self,
        progress: Progress,
        probe: Callable[[], tuple[int, dict[str, Any]]],
        *,
        interval_s: float = 5.0,
        upload_interval_s: float = 20.0,
    ) -> None:
        self._progress = progress
        self._probe = probe
        self._interval = max(0.05, float(interval_s))
        self._upload_interval = max(0.05, float(upload_interval_s))
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_epoch = -1
        self._last_upload = 0.0

    def start(self) -> None:
        """Start the daemon pumper. A second start while running is a no-op."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run,
            name="nf-progress-watchdog",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        """Signal the thread, wait for it, then perform one final flush."""
        if self._thread is None:
            return
        self._stop.set()
        self._thread.join(timeout=30)
        self._tick(force_upload=True)
        self._thread = None

    def _run(self) -> None:
        """Thread body: probe on every interval until stop() is signalled."""
        while not self._stop.wait(self._interval):
            self._tick(force_upload=False)

    def _tick(self, *, force_upload: bool) -> None:
        """Run one probe cycle, translating results into Progress calls.

        Probe exceptions are swallowed (with a single warning) so a transient
        unreadable log or missing directory only delays the next tick. The
        epoch is clamped to the announced total minus one: the worker assigns
        100% itself when the run completes, so a live document must never
        report a finished-looking run.
        """
        try:
            epoch, metrics = self._probe()
        except Exception as exc:  # noqa: BLE001 - contained by contract
            print(f"[progress] probe failed (non-fatal): {exc}", flush=True)
            return
        epoch = max(0, min(int(epoch), self._progress.total - 1))
        now = time.monotonic()
        if epoch != self._last_epoch:
            # New epoch: append the curve row and upload immediately, even
            # when epochs are shorter than the throttle window.
            self._progress.log(epoch, metrics)
            self._last_epoch = epoch
            self._last_upload = now
        elif force_upload or now - self._last_upload >= self._upload_interval:
            self._progress.write(epoch, metrics)
            self._last_upload = now
