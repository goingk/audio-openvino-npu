"""Isolated Qwen3 ASR pacing worker for streaming TTS concurrency tests.

The worker deliberately uses the untouched ``openvino-pre`` GenAI stack.  Run
hardware measurements through the orchestrator, which invokes this file with
``python -I -B -X utf8``.  Model inputs are read-only; compiled-model cache and
JSON evidence stay below the requested output/cache directories.

Modes
-----
one-shot
    Load, warm, and run a fixed number of requests spaced from a common start.

serve
    Load and warm once, emit a ``ready`` JSON event, then accept line commands.
    The TTS benchmark uses this mode to run ASR and TTS at the same time::

        GO {"label":"G__k4__timed__00","max_calls":0,"interval_seconds":0.1}
        STOP
        SHUTDOWN

    Each event is one line prefixed by ``STREAMING_ASR_EVENT ``.  Every ``GO``
    owns an independent stop Event.  STOP marks the active event and any queued
    GO events immediately, so a pre-start STOP is never cleared.  ``GO`` starts
    a continuous 0.1 s session; ``max_calls=0`` means run until ``STOP``.

Measured values include process load time, warmup calls, every request's
monotonic/epoch timestamps, scheduled lateness, duration, transcript, expected
text match, and whether that request actually overlaps a TTS request (the
orchestrator adds the TTS interval).  Per-request failures are retained and the
worker exits non-zero when a fatal load or any timed ASR request failed.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import hashlib
import json
import math
import os
import platform
import queue
import sys
import threading
import time
import traceback
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Iterable, Mapping

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

DEFAULT_ASR_ROOT = Path("D:/project/audio/asr")
DEFAULT_MODEL_DIR = DEFAULT_ASR_ROOT / "models" / "Qwen3-ASR-0.6B-ov-int4"
DEFAULT_SAMPLE = DEFAULT_ASR_ROOT / "benchmark" / "sample.wav"
DEFAULT_EXPECTED_TEXT = (
    "今天天气不错，我们一起测试语音识别模型的运行速度。"
    "这个测试会比较不同的推理后端。"
)
EVENT_PREFIX = "STREAMING_ASR_EVENT "
TARGET_SAMPLE_RATE = 16_000
ASR_INTERVAL_SECONDS = 0.1
STOCK_GENAI_RELATIVE = Path("Lib") / "site-packages" / "openvino_genai"


@dataclasses.dataclass(frozen=True)
class ServeCommand:
    """One ordered serve-mode command and its session-local stop signal."""

    operation: str
    argument: str = ""
    raw: str = ""
    stop_event: threading.Event | None = None


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds")


def percentile(values: Iterable[float], q: float) -> float | None:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return None
    position = (len(ordered) - 1) * q / 100.0
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def summary(values: Iterable[float]) -> dict[str, Any]:
    data = [float(value) for value in values]
    if not data:
        return {
            "count": 0,
            "p50": None,
            "p95": None,
            "mean": None,
            "min": None,
            "max": None,
        }
    return {
        "count": len(data),
        "p50": percentile(data, 50),
        "p95": percentile(data, 95),
        "mean": sum(data) / len(data),
        "min": min(data),
        "max": max(data),
    }


def error_text(exc: BaseException) -> str:
    return "".join(traceback.format_exception_only(type(exc), exc)).strip()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def asset_manifest(path: Path) -> dict[str, Any]:
    """Return deterministic hashes for an input file or a model directory."""
    resolved = path.expanduser().resolve()
    files = [resolved] if resolved.is_file() else sorted(
        item for item in resolved.rglob("*") if item.is_file()
    )
    entries: list[dict[str, Any]] = []
    for item in files:
        try:
            relative = item.relative_to(resolved).as_posix() if resolved.is_dir() else item.name
            entries.append(
                {
                    "path": str(item),
                    "relative_path": relative,
                    "bytes": item.stat().st_size,
                    "sha256": sha256(item),
                }
            )
        except OSError as exc:  # noqa: BLE001
            entries.append({"path": str(item), "error": error_text(exc)})
    canonical = json.dumps(
        [
            (entry.get("relative_path"), entry.get("bytes"), entry.get("sha256"))
            for entry in entries
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    complete = bool(entries) and all(
        isinstance(entry.get("sha256"), str)
        and len(entry["sha256"]) == 64
        and isinstance(entry.get("bytes"), int)
        and entry["bytes"] >= 0
        and not entry.get("error")
        for entry in entries
    )
    return {
        "path": str(resolved),
        "kind": "file" if resolved.is_file() else "directory",
        "file_count": len(entries),
        "total_bytes": sum(int(entry.get("bytes") or 0) for entry in entries),
        "manifest_sha256": hashlib.sha256(canonical).hexdigest(),
        "complete": complete,
        "files": entries,
    }


def stock_genai_module_record(
    genai: Any,
    *,
    python_prefix: Path | None = None,
) -> dict[str, Any]:
    prefix = (python_prefix or Path(sys.prefix)).expanduser().resolve()
    expected_package = (prefix / STOCK_GENAI_RELATIVE).resolve()
    raw_module = getattr(genai, "__file__", None)
    module_path = Path(str(raw_module)).resolve() if raw_module else None
    lexical_package = (
        (python_prefix or Path(sys.prefix)).expanduser().absolute()
        / STOCK_GENAI_RELATIVE
    )
    lexical_module = (
        Path(str(raw_module)).expanduser().absolute() if raw_module else None
    )
    inside = bool(
        module_path is not None
        and (module_path == expected_package or expected_package in module_path.parents)
    )
    lexical_inside = bool(
        lexical_module is not None
        and (
            lexical_module == lexical_package
            or lexical_package in lexical_module.parents
        )
    )
    built_path = "genai-build" in str(module_path).lower() if module_path else False
    record = {
        "passed": bool(inside and lexical_inside and not built_path),
        "expected_package": str(expected_package),
        "lexical_expected_package": str(lexical_package),
        "module_path": None if module_path is None else str(module_path),
        "lexical_module_path": (
            None if lexical_module is None else str(lexical_module)
        ),
        "inside_expected_package": inside,
        "lexical_inside_expected_package": lexical_inside,
        "contains_genai_build": built_path,
        "path_rule": "resolved module must be below sys.prefix/Lib/site-packages/openvino_genai",
    }
    if not record["passed"]:
        raise RuntimeError(
            "stock openvino_genai module path rejection: "
            f"module={record['module_path']!r}, expected below {expected_package}"
        )
    return record


RUNTIME_BINARY_SUFFIXES = frozenset({".dll", ".pyd", ".so", ".dylib"})


def is_loaded_runtime_binary(path: Path) -> bool:
    """Return true only for executable OpenVINO runtime modules.

    Model asset files such as ``openvino_tokenizer.bin`` may be memory-mapped
    by GenAI and contain ``openvino`` in their names, but they are not runtime
    binaries and must not be held to the site-packages path rule.
    """

    candidate = Path(path)
    if candidate.suffix.lower() not in RUNTIME_BINARY_SUFFIXES:
        return False
    parts = [part.casefold() for part in candidate.parts]
    if any(part in {"openvino", "openvino_genai", "openvino_tokenizers"}
           for part in parts):
        return True
    # A package DLL copied to an arbitrary working directory still needs to be
    # visible so the gate can reject a non-stock runtime path.
    return candidate.name.casefold().startswith("openvino")


def loaded_binary_evidence() -> dict[str, Any]:
    """Hash OpenVINO-family binaries after the ASR pipeline has been loaded."""
    record: dict[str, Any] = {
        "checked_after_pipeline_load": True,
        "provider": "psutil.Process.memory_maps",
        "binaries": [],
        "errors": [],
    }
    seen: set[str] = set()
    try:
        import psutil

        for mapping in psutil.Process().memory_maps(grouped=False):
            raw_path = getattr(mapping, "path", None)
            if not raw_path:
                continue
            candidate = Path(str(raw_path)).resolve()
            if not is_loaded_runtime_binary(candidate):
                continue
            key = str(candidate).casefold()
            if key in seen:
                continue
            seen.add(key)
            entry: dict[str, Any] = {"path": str(candidate), "mapped": True}
            try:
                entry["sha256"] = sha256(candidate)
                entry["bytes"] = candidate.stat().st_size
            except OSError as exc:  # noqa: BLE001
                entry["error"] = error_text(exc)
                record["errors"].append(f"{candidate}: {error_text(exc)}")
            record["binaries"].append(entry)
    except Exception as exc:  # noqa: BLE001
        record["errors"].append(error_text(exc))
    record["binaries"].sort(key=lambda item: str(item.get("path", "")).casefold())
    record["complete"] = bool(record["binaries"]) and not record["errors"] and all(
        bool(item.get("sha256")) for item in record["binaries"]
    )
    return record


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def emit_event(event: str, **fields: Any) -> None:
    payload = {"event": event, "emitted_epoch_ns": time.time_ns(), **fields}
    sys.stdout.write(EVENT_PREFIX + json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def read_audio(path: Path) -> list[float]:
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    audio, sample_rate = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sample_rate <= 0:
        raise ValueError(f"invalid sample rate {sample_rate!r} in {path}")
    if sample_rate != TARGET_SAMPLE_RATE:
        audio = resample_poly(audio, TARGET_SAMPLE_RATE, sample_rate)
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if not audio.size:
        raise ValueError(f"WAV contains no samples: {path}")
    if not np.isfinite(audio).all():
        raise ValueError(f"WAV contains non-finite samples: {path}")
    return audio.tolist()


def package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def genai_version(genai: Any) -> str | None:
    getter = getattr(genai, "get_version", None)
    if callable(getter):
        try:
            return str(getter())
        except Exception:  # noqa: BLE001
            pass
    value = getattr(genai, "__version__", None)
    if value:
        return str(value)
    return package_version("openvino-genai")


def actual_device_record(openvino: Any, device: str) -> dict[str, Any]:
    record: dict[str, Any] = {
        "requested": device,
        "execution_confirmed": False,
        "evidence_scope": [
            "requested device name",
            "OpenVINO available_devices",
            "OpenVINO physical-device properties",
        ],
        "limitation": (
            "The ASR pipeline does not expose per-inference EXECUTION_DEVICES here; "
            "these fields prove request and device reachability, not executed placement."
        ),
    }
    try:
        core = openvino.Core()
        record["available_devices"] = list(core.available_devices)
        for property_name in ("FULL_DEVICE_NAME", "DEVICE_ARCHITECTURE"):
            try:
                record[property_name.lower()] = str(core.get_property(device, property_name))
            except Exception as exc:  # noqa: BLE001
                record[f"{property_name.lower()}_error"] = error_text(exc)
    except Exception as exc:  # noqa: BLE001
        record["query_error"] = error_text(exc)
    return record


def build_pipeline(
    args: argparse.Namespace,
    cache_dir: Path,
    *,
    sample_path: Path,
    audio: list[float],
) -> tuple[Any, dict[str, Any]]:
    import openvino as ov
    import openvino_genai as genai

    module_before_load = stock_genai_module_record(genai)
    module_path = Path(module_before_load["module_path"])

    cache_dir.mkdir(parents=True, exist_ok=True)
    properties: dict[str, Any] = {"CACHE_DIR": str(cache_dir)}
    if args.device == "NPU":
        properties["MAX_PROMPT_LEN"] = int(args.max_prompt_len)

    started_perf_ns = time.perf_counter_ns()
    started_epoch_ns = time.time_ns()
    pipeline = genai.ASRPipeline(str(args.model_dir), args.device, **properties)
    load_ns = time.perf_counter_ns() - started_perf_ns
    # Re-resolve after native libraries and the model have loaded.  This catches
    # an import or path mutation that happened during pipeline construction.
    module_after_load = stock_genai_module_record(genai)
    import numpy as np

    normalized_audio = np.asarray(audio, dtype="<f4").reshape(-1)
    runtime_assets = {
        "checked_after_pipeline_load": True,
        "interpreter": asset_manifest(Path(sys.executable)),
        "module": asset_manifest(module_path.parent),
        "loaded_binaries": loaded_binary_evidence(),
        "model": asset_manifest(Path(args.model_dir)),
        "input": {
            "asset": asset_manifest(sample_path),
            "sample_rate": TARGET_SAMPLE_RATE,
            "normalized_float32_le_sha256": hashlib.sha256(
                normalized_audio.tobytes()
            ).hexdigest(),
            "normalized_samples": int(normalized_audio.size),
        },
    }
    required_manifests = (
        runtime_assets["interpreter"],
        runtime_assets["module"],
        runtime_assets["model"],
        runtime_assets["input"]["asset"],
    )
    runtime_assets["hashes_complete"] = all(
        item.get("complete") is True
        and int(item.get("file_count") or 0) > 0
        and len(item.get("files") or []) == int(item.get("file_count") or 0)
        for item in required_manifests
    )
    metadata = {
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "sys_prefix": sys.prefix,
        "isolated_mode": bool(sys.flags.isolated),
        "openvino_version": str(ov.__version__),
        "openvino_genai_version": genai_version(genai),
        "openvino_tokenizers_version": package_version("openvino-tokenizers"),
        "genai_module": str(module_path),
        "stock_genai": {
            **module_after_load,
            "checked_before_pipeline_load": module_before_load,
            "checked_after_pipeline_load": module_after_load,
        },
        "stock_genai_verified": True,
        "runtime_assets": runtime_assets,
        "pipeline_properties": properties,
        "actual_device": actual_device_record(ov, args.device),
        "load_seconds": load_ns / 1e9,
        "load_started_epoch_ns": started_epoch_ns,
        "load_finished_epoch_ns": time.time_ns(),
    }
    return pipeline, metadata


def invoke_once(
    pipeline: Any,
    audio: list[float],
    *,
    language: str,
    max_new_tokens: int,
    expected_text: str | None,
    scheduled_epoch_ns: int | None = None,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "scheduled_epoch_ns": scheduled_epoch_ns,
        "start_epoch_ns": None,
        "end_epoch_ns": None,
        "start_perf_ns": None,
        "end_perf_ns": None,
        "seconds": None,
        "scheduled_lateness_seconds": None,
        "transcript": None,
        "expected_match": None,
        "status": "error",
    }
    started_perf_ns = time.perf_counter_ns()
    started_epoch_ns = time.time_ns()
    entry["start_epoch_ns"] = started_epoch_ns
    entry["start_perf_ns"] = started_perf_ns
    if scheduled_epoch_ns is not None:
        entry["scheduled_lateness_seconds"] = max(
            0.0, (started_epoch_ns - scheduled_epoch_ns) / 1e9
        )
    try:
        generated = pipeline.generate(
            audio,
            language=language,
            max_new_tokens=max_new_tokens,
        )
        transcript = str(generated).strip()
        if transcript.startswith("[ERROR]"):
            raise RuntimeError(transcript)
        entry["transcript"] = transcript
        entry["expected_match"] = (
            None if expected_text is None else transcript == expected_text
        )
        entry["status"] = "ok"
    except Exception as exc:  # noqa: BLE001
        entry["error"] = error_text(exc)
        entry["traceback"] = traceback.format_exc()
    finally:
        finished_perf_ns = time.perf_counter_ns()
        entry["end_perf_ns"] = finished_perf_ns
        entry["end_epoch_ns"] = time.time_ns()
        entry["seconds"] = (finished_perf_ns - started_perf_ns) / 1e9
    return entry


def summarize_calls(calls: list[dict[str, Any]]) -> dict[str, Any]:
    successes = [call for call in calls if call.get("status") == "ok"]
    timed = summary(
        call["seconds"]
        for call in calls
        if call.get("seconds") is not None
    )
    lateness = summary(
        call["scheduled_lateness_seconds"]
        for call in calls
        if call.get("scheduled_lateness_seconds") is not None
    )
    comparisons = [
        bool(call["expected_match"])
        for call in calls
        if call.get("expected_match") is not None
    ]
    return {
        "call_count": len(calls),
        "success_count": len(successes),
        "error_count": len(calls) - len(successes),
        "seconds": timed,
        "scheduled_lateness_seconds": lateness,
        "transcript_match_count": sum(comparisons),
        "transcript_compared_count": len(comparisons),
        "all_compared_transcripts_match": (
            all(comparisons) if comparisons else None
        ),
    }


def scheduled_session(
    pipeline: Any,
    audio: list[float],
    *,
    label: str,
    interval_seconds: float,
    max_calls: int,
    language: str,
    max_new_tokens: int,
    expected_text: str | None,
    stop_event: threading.Event,
) -> dict[str, Any]:
    session: dict[str, Any] = {
        "label": label,
        "interval_seconds": interval_seconds,
        "schedule_policy": "fixed_deadline_no_drop",
        "queue_drop_count": 0,
        "max_calls": max_calls,
        "started_epoch_ns": time.time_ns(),
        "started_perf_ns": time.perf_counter_ns(),
        "ended_epoch_ns": None,
        "ended_perf_ns": None,
        "wall_seconds": None,
        "calls": [],
        "status": "ok",
    }
    anchor_epoch_ns = session["started_epoch_ns"]
    anchor_perf_ns = session["started_perf_ns"]
    emit_event("session_start", label=label)
    index = 0
    while not stop_event.is_set() and (max_calls == 0 or index < max_calls):
        deadline_perf_ns = anchor_perf_ns + round(index * interval_seconds * 1e9)
        remaining_seconds = (deadline_perf_ns - time.perf_counter_ns()) / 1e9
        if remaining_seconds > 0:
            stop_event.wait(remaining_seconds)
        if stop_event.is_set():
            break
        scheduled_epoch_ns = anchor_epoch_ns + round(
            index * interval_seconds * 1e9
        )
        session["calls"].append(
            invoke_once(
                pipeline,
                audio,
                language=language,
                max_new_tokens=max_new_tokens,
                expected_text=expected_text,
                scheduled_epoch_ns=scheduled_epoch_ns,
            )
        )
        index += 1
    session["ended_epoch_ns"] = time.time_ns()
    session["ended_perf_ns"] = time.perf_counter_ns()
    session["wall_seconds"] = (
        session["ended_perf_ns"] - session["started_perf_ns"]
    ) / 1e9
    session["summary"] = summarize_calls(session["calls"])
    if session["summary"]["error_count"]:
        session["status"] = "error"
    emit_event("session_end", label=label, session=session)
    return session


def serve(
    pipeline: Any,
    audio: list[float],
    args: argparse.Namespace,
    report: dict[str, Any],
) -> int:
    commands: queue.Queue[ServeCommand | None] = queue.Queue()
    shutdown = threading.Event()
    events_lock = threading.Lock()
    pending_stops: set[threading.Event] = set()

    def remember_session_event(stop_event: threading.Event) -> None:
        with events_lock:
            pending_stops.add(stop_event)

    def forget_session_event(stop_event: threading.Event) -> None:
        with events_lock:
            pending_stops.discard(stop_event)

    def stop_all_known_sessions() -> None:
        # STOP is consumed by the reader thread so it can mark an already queued
        # GO before the main thread starts that session.  Events are never
        # cleared here or at GO launch; each GO owns a fresh Event.
        with events_lock:
            current = tuple(pending_stops)
        for stop_event in current:
            stop_event.set()

    def read_commands() -> None:
        for raw_line in sys.stdin:
            command = raw_line.strip()
            operation = command.partition(" ")[0].upper()
            _, _, argument = command.partition(" ")
            if operation == "GO":
                stop_event = threading.Event()
                remember_session_event(stop_event)
                commands.put(
                    ServeCommand(
                        operation="GO",
                        argument=argument,
                        raw=command,
                        stop_event=stop_event,
                    )
                )
            elif operation == "STOP":
                stop_all_known_sessions()
            elif operation == "SHUTDOWN":
                stop_all_known_sessions()
                shutdown.set()
                commands.put(ServeCommand(operation="SHUTDOWN", raw=command))
                return
            elif command:
                commands.put(
                    ServeCommand(operation=operation, argument=argument, raw=command)
                )
        stop_all_known_sessions()
        shutdown.set()
        commands.put(None)

    threading.Thread(target=read_commands, name="asr-control", daemon=True).start()
    emit_event("ready", device=args.device, pid=os.getpid())

    while not shutdown.is_set():
        try:
            command = commands.get(timeout=0.25)
        except queue.Empty:
            continue
        if command is None:
            stop_all_known_sessions()
            shutdown.set()
            break
        operation = command.operation
        if operation == "STOP":
            stop_all_known_sessions()
            continue
        if operation == "SHUTDOWN":
            stop_all_known_sessions()
            shutdown.set()
            continue
        if operation != "GO":
            emit_event("command_error", command=command.raw, error="unknown command")
            continue
        stop_event = command.stop_event
        assert stop_event is not None
        try:
            payload = json.loads(command.argument) if command.argument.strip() else {}
            if not isinstance(payload, dict):
                raise ValueError("GO payload must be a JSON object")
            label = str(payload.get("label", f"session-{len(report['sessions'])}"))
            interval_seconds = float(payload.get("interval_seconds", args.interval))
            max_calls = int(payload.get("max_calls", 0))
            if not math.isclose(interval_seconds, ASR_INTERVAL_SECONDS, abs_tol=1e-12):
                raise ValueError(
                    f"interval_seconds must be {ASR_INTERVAL_SECONDS:.1f}s exactly"
                )
            if max_calls < 0:
                raise ValueError("max_calls must be >= 0")
        except Exception as exc:  # noqa: BLE001
            forget_session_event(stop_event)
            emit_event("command_error", command=command.raw, error=error_text(exc))
            continue
        try:
            session = scheduled_session(
                pipeline,
                audio,
                label=label,
                interval_seconds=interval_seconds,
                max_calls=max_calls,
                language=args.language,
                max_new_tokens=args.max_new_tokens,
                expected_text=args.expected_text,
                stop_event=stop_event,
            )
            report["sessions"].append(session)
            if args.out:
                atomic_write_json(args.out, report)
        finally:
            forget_session_event(stop_event)
    stop_all_known_sessions()
    errors = sum(
        int((session.get("summary") or {}).get("error_count", 0))
        for session in report["sessions"]
    )
    report["status"] = "partial" if errors else "ok"
    return 2 if errors else 0


def display_path(path: Path | None) -> str | None:
    return None if path is None else str(path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("GPU", "NPU"), required=True)
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--sample", default=str(DEFAULT_SAMPLE))
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--out", default=None, help="final JSON report")
    parser.add_argument("--language", default="Chinese")
    parser.add_argument("--expected-text", default=DEFAULT_EXPECTED_TEXT)
    parser.add_argument("--max-prompt-len", type=int, default=192)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument(
        "--interval",
        "--interval-seconds",
        type=float,
        choices=(ASR_INTERVAL_SECONDS,),
        default=ASR_INTERVAL_SECONDS,
    )
    parser.add_argument("--serve", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.device = args.device.upper()
    if args.warmups < 0 or args.count < 0:
        raise SystemExit("[error] warmups/count must be non-negative")
    if not args.serve and args.count < 1:
        raise SystemExit("[error] one-shot mode requires --count >= 1")

    model_dir = Path(args.model_dir).expanduser().resolve()
    sample = Path(args.sample).expanduser().resolve()
    cache_dir = Path(args.cache_dir).expanduser().resolve()
    out_path = Path(args.out).expanduser().resolve() if args.out else None
    args.model_dir = str(model_dir)
    args.out = out_path
    report: dict[str, Any] = {
        "schema_version": 1,
        "kind": "streaming_tts_asr_worker",
        "status": "initializing",
        "mode": "serve" if args.serve else "one_shot",
        "device": args.device,
        "pid": os.getpid(),
        "started_utc": utc_now(),
        "finished_utc": None,
        "python": sys.executable,
        "isolated_mode": bool(sys.flags.isolated),
        "cwd": str(Path.cwd()),
        "model_dir": str(model_dir),
        "sample": str(sample),
        "language": args.language,
        "expected_text": args.expected_text,
        "max_prompt_len": args.max_prompt_len,
        "max_new_tokens": args.max_new_tokens,
        "cache_dir": str(cache_dir),
        "out_path": display_path(out_path),
        "sample_sha256": None,
        "warmups": [],
        "sessions": [],
        "load_seconds": None,
        "runtime": None,
        "error": None,
    }
    exit_code = 1
    try:
        for required in (model_dir, sample):
            if not required.exists():
                raise FileNotFoundError(required)
        report["sample_sha256"] = sha256(sample)
        audio = read_audio(sample)
        report["audio_samples_16k"] = len(audio)
        report["audio_seconds"] = len(audio) / TARGET_SAMPLE_RATE
        pipeline, metadata = build_pipeline(
            args,
            cache_dir,
            sample_path=sample,
            audio=audio,
        )
        report["runtime"] = metadata
        report["load_seconds"] = metadata["load_seconds"]
        report["status"] = "warming"
        for index in range(args.warmups):
            warmup = invoke_once(
                pipeline,
                audio,
                language=args.language,
                max_new_tokens=args.max_new_tokens,
                expected_text=args.expected_text,
                scheduled_epoch_ns=time.time_ns(),
            )
            warmup["index"] = index
            report["warmups"].append(warmup)
            print(
                f"[ASR {args.device}] warmup {index + 1}/{args.warmups}: "
                f"{warmup['seconds']:.3f}s",
                flush=True,
            )

        if args.serve:
            report["status"] = "ready"
            if out_path:
                atomic_write_json(out_path, report)
            exit_code = serve(pipeline, audio, args, report)
        else:
            stop_event = threading.Event()
            session = scheduled_session(
                pipeline,
                audio,
                label="one_shot",
                interval_seconds=args.interval,
                max_calls=args.count,
                language=args.language,
                max_new_tokens=args.max_new_tokens,
                expected_text=args.expected_text,
                stop_event=stop_event,
            )
            report["sessions"].append(session)
            report["status"] = session["status"]
            exit_code = 0 if session["status"] == "ok" else 2
    except Exception as exc:  # noqa: BLE001
        report["status"] = "error"
        report["error"] = error_text(exc)
        report["traceback"] = traceback.format_exc()
        print(report["traceback"], file=sys.stderr, flush=True)
    finally:
        report["finished_utc"] = utc_now()
        if out_path:
            try:
                atomic_write_json(out_path, report)
            except Exception as exc:  # noqa: BLE001
                print(f"failed to write {out_path}: {exc}", file=sys.stderr, flush=True)
                exit_code = 1
        if args.serve and report.get("status") not in {"error", "ready"}:
            emit_event("shutdown", status=report.get("status"), report=display_path(out_path))
        if out_path:
            print(f"ASR report -> {out_path}", flush=True)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
