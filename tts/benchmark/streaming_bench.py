"""Measure true TTS streaming and concurrent Qwen3 ASR.

The public command launches one isolated Python process and one cache tree per
``candidate x chunk_frames`` pair.  A child constructs ``StreamingTTS`` once,
records cold setup separately from warmup, then measures warm requests.  For
each successful request it retains callback arrival timestamps, chunk sizes,
first-block and first-audible timing, instantaneous playback underruns, total
wall time/RTF, samples, codec-frame evidence, and stop reason.  Repeated-run
p50/p95 values are calculated only from timed requests.

ASR concurrency uses ``streaming_asr_worker.py`` in a separate ``python -I``
process.  The ASR worker loads and warms the untouched openvino-pre stock GenAI
INT4 model before a session begins, then receives fixed 0.1 s calls while the
TTS request is executing.  Coverage is the union of successful, correct ASR
inference intervals intersected with each TTS request interval; it must reach
80% of that request's wall time.  ``status`` reports measurement completion and
``selection_eligible`` reports whether every protocol and device gate passed.

Example::

    openvino-pre/python.exe -I -B -X utf8 benchmark/streaming_bench.py \
      --candidates F,H1 --chunk-frames 4,8 --tag stream-gate \
      --rounds 2 --warmup 3 --timed 10 \
      --asr-devices GPU,NPU --asr-tts-runs 10 --asr-interval 0.1

Use ``--print-schema`` to print the top-level report schema.  Use ``--dry-run``
to validate candidate expansion, paths, and child commands without importing
OpenVINO or allocating a device.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import hashlib
import importlib
import inspect
import json
import math
import os
import platform
import queue
import re
import secrets
import subprocess
import sys
import threading
import time
import traceback
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CANDIDATES_FILE = ROOT / "runs" / "tts-npu-20261114" / "candidates.json"
DEFAULT_MODEL_DIR = ROOT / "models" / "Qwen3-TTS-12Hz-0.6B-Base-ov"
DEFAULT_OUT_DIR = ROOT / "runs" / "tts-stream-20261115" / "streaming"
DEFAULT_ASR_PYTHON = Path("C:/Users/78161/miniconda3/envs/openvino-pre/python.exe")
DEFAULT_ASR_MODEL = Path("D:/project/audio/asr/models/Qwen3-ASR-0.6B-ov-int4")
DEFAULT_ASR_SAMPLE = Path("D:/project/audio/asr/benchmark/sample.wav")
DEFAULT_GENAI_BUILD = ROOT / "runs" / "tts-npu-20261114" / "genai-build"
DEFAULT_TEXT = "今天天气真不错，我们下午一起去公园散步吧。"
DEFAULT_ASR_EXPECTED = (
    "今天天气不错，我们一起测试语音识别模型的运行速度。"
    "这个测试会比较不同的推理后端。"
)
ASR_WORKER = ROOT / "benchmark" / "streaming_asr_worker.py"
ASR_EVENT_PREFIX = "STREAMING_ASR_EVENT "
SAFE_COMPONENT = re.compile(r"^[A-Za-z0-9_.-]+$")
DEVICES = {"CPU", "GPU", "NPU"}
SAMPLES_PER_CODEC_FRAME = 1_920
PLAYBACK_RATE = 24_000
ASR_INTERVAL_SECONDS = 0.1
ASR_COVERAGE_MIN_RATIO = 0.80
TTS_DEVICE_STAGE_EXPECTATIONS = (
    ("talker_model(generate)", "talker_model"),
    ("code_predictor_model", "code_predictor_model"),
)


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds")


def error_text(exc: BaseException) -> str:
    return "".join(traceback.format_exception_only(type(exc), exc)).strip()


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def percentile(values: Iterable[float], q: float) -> float | None:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return None
    position = (len(ordered) - 1) * q / 100.0
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def timing_summary(values: Iterable[float | int | None]) -> dict[str, Any]:
    data = [
        float(value)
        for value in values
        if value is not None and math.isfinite(float(value))
    ]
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


def jsonable(value: Any, *, depth: int = 0) -> Any:
    if depth > 5:
        return f"<max-depth {type(value).__name__}>"
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {
            str(key): jsonable(item, depth=depth + 1)
            for key, item in value.items()
            if not callable(item)
        }
    if isinstance(value, (list, tuple)):
        if len(value) > 256:
            return f"<sequence len={len(value)}>"
        return [jsonable(item, depth=depth + 1) for item in value]
    if dataclasses.is_dataclass(value):
        return jsonable(dataclasses.asdict(value), depth=depth + 1)
    shape = getattr(value, "shape", None)
    if shape is not None:
        return {
            "type": type(value).__name__,
            "shape": [int(item) for item in shape],
            "dtype": str(getattr(value, "dtype", "")),
        }
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return jsonable(item(), depth=depth + 1)
        except Exception:  # noqa: BLE001
            pass
    namespace = getattr(value, "__dict__", None)
    if isinstance(namespace, dict):
        return jsonable(namespace, depth=depth + 1)
    return f"<{type(value).__module__}.{type(value).__qualname__}>"


def value_from(value: Any, names: Sequence[str], default: Any = None) -> Any:
    if isinstance(value, Mapping):
        for name in names:
            if name in value:
                return value[name]
    for name in names:
        if hasattr(value, name):
            try:
                return getattr(value, name)
            except Exception:  # noqa: BLE001
                continue
    return default


def result_metadata(result: Any) -> dict[str, Any]:
    names = (
        "status",
        "stop_reason",
        "samples",
        "sample_count",
        "num_samples",
        "output_samples",
        "generated_frames",
        "emitted_samples",
        "decoded_chunks",
        "cancelled",
        "error",
        "error_message",
        "error_detail",
        "message",
        "native_seconds",
        "decode_seconds",
        "total_seconds",
        "first_code_seconds",
        "first_pcm_seconds",
        "voice_cache_hit",
        "voice_prepare_seconds",
        "codec_frames",
        "output_frames",
        "speaker_embedding",
        "ref_codec_ids",
        "resolved_devices",
        "device_report",
        "devices",
        "metadata",
    )
    metadata: dict[str, Any] = {}
    for name in names:
        value = value_from(result, (name,), None)
        if value is not None:
            metadata[name] = jsonable(value)
    if isinstance(result, Mapping):
        for key, value in result.items():
            if str(key) not in metadata and not isinstance(value, (bytes, bytearray)):
                metadata[str(key)] = jsonable(value)
    elif dataclasses.is_dataclass(result):
        metadata["result"] = jsonable(result)
    return metadata


def require_safe_component(kind: str, value: str) -> None:
    if not SAFE_COMPONENT.fullmatch(value):
        raise ValueError(
            f"{kind} {value!r} must contain only letters, digits, '.', '_', or '-'"
        )


def normalized_devices(spec: Mapping[str, Any]) -> dict[str, str]:
    raw = dict(spec.get("devices") or {})
    roles = spec.get("roles")
    if isinstance(roles, Mapping):
        aliases = {
            "talker": ("talker_model", "talker_embeddings", "text_embeddings"),
            "predictor": ("code_predictor_model", "code_predictor_embeddings"),
            "decoder": ("codec_decoder",),
            "encoder": ("codec_encoder", "speaker_encoder"),
        }
        for role, device in roles.items():
            if role not in aliases:
                raise ValueError(f"unknown compact role {role!r}; use {sorted(aliases)}")
            normalized = str(device).upper()
            if normalized not in DEVICES:
                raise ValueError(f"invalid device {device!r} for role {role!r}")
            for target in aliases[role]:
                raw.setdefault(target, normalized)
    result: dict[str, str] = {}
    for role, device in raw.items():
        normalized = str(device).upper()
        if normalized not in DEVICES:
            raise ValueError(f"invalid device {device!r} for role {role!r}")
        result[str(role)] = normalized
    return result


def normalize_spec(candidate: str, raw: Mapping[str, Any]) -> dict[str, Any]:
    require_safe_component("candidate", candidate)
    if not isinstance(raw, Mapping):
        raise ValueError(f"candidate {candidate} spec must be an object")
    spec = dict(raw)
    devices = normalized_devices(spec)
    primary = str(spec.get("device", "")).upper()
    if not primary:
        primary = next((device for device in devices.values() if device == "NPU"), "")
        primary = primary or next(iter(devices.values()), "CPU")
    if primary not in DEVICES:
        raise ValueError(f"candidate {candidate} has invalid device {primary!r}")
    env = spec.get("env") or {}
    if not isinstance(env, Mapping):
        raise ValueError(f"candidate {candidate} env must be an object")
    for name, value in env.items():
        if not isinstance(name, str) or not name or "=" in name:
            raise ValueError(f"candidate {candidate} has invalid env name {name!r}")
        if value is not None and not isinstance(value, (str, int, float, bool)):
            raise ValueError(f"candidate {candidate} env {name!r} is not scalar")
    spec["device"] = primary
    spec["devices"] = devices
    spec["env"] = dict(env)
    return spec


def role_candidate_spec(expression: str) -> tuple[str, dict[str, Any]]:
    candidate, separator, assignments = expression.partition(":")
    if not separator or not candidate or not assignments:
        raise ValueError(
            "--role-candidate must look like NAME:talker=NPU,predictor=NPU,decoder=GPU"
        )
    roles: dict[str, str] = {}
    for assignment in assignments.split(","):
        role, equals, device = assignment.partition("=")
        if not equals or not role.strip() or not device.strip():
            raise ValueError(f"invalid role assignment {assignment!r}")
        roles[role.strip()] = device.strip().upper()
    return candidate.strip(), {
        "roles": roles,
        "env": {},
        "note": "created by --role-candidate",
    }


def load_candidate_specs(args: argparse.Namespace) -> dict[str, dict[str, Any]]:
    specs: dict[str, dict[str, Any]] = {}
    if args.candidates_file:
        path = Path(args.candidates_file).expanduser().resolve()
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"candidate file must contain an object: {path}")
        specs.update(payload)
    for raw_expression in args.role_candidate:
        candidate, raw_spec = role_candidate_spec(raw_expression)
        specs[candidate] = raw_spec
    if args.candidate_json:
        for source in args.candidate_json:
            payload = json.loads(source)
            if not isinstance(payload, dict):
                raise ValueError("--candidate-json must decode to an object")
            for candidate, raw_spec in payload.items():
                specs[str(candidate)] = raw_spec
    return {
        str(candidate): normalize_spec(str(candidate), raw_spec)
        for candidate, raw_spec in specs.items()
    }


def parse_csv(raw: str) -> list[str]:
    values = [item.strip() for item in raw.split(",") if item.strip()]
    if not values:
        raise ValueError("comma-separated list is empty")
    return values


def expand_jobs(
    args: argparse.Namespace,
    specs: Mapping[str, Mapping[str, Any]],
) -> list[tuple[str, int, dict[str, Any]]]:
    candidate_ids = parse_csv(args.candidates)
    chunk_frames = [int(value) for value in parse_csv(args.chunk_frames)]
    duplicate_ids = sorted({item for item in candidate_ids if candidate_ids.count(item) > 1})
    if duplicate_ids:
        raise ValueError(f"duplicate candidates: {duplicate_ids}")
    duplicate_chunks = sorted({item for item in chunk_frames if chunk_frames.count(item) > 1})
    if duplicate_chunks:
        raise ValueError(f"duplicate chunk frames: {duplicate_chunks}")
    for chunk in chunk_frames:
        if chunk < 1:
            raise ValueError("chunk frames must be positive")
    jobs: list[tuple[str, int, dict[str, Any]]] = []
    for candidate in candidate_ids:
        if candidate not in specs:
            raise ValueError(f"unknown candidate {candidate}; available: {sorted(specs)}")
        for chunk in chunk_frames:
            jobs.append((candidate, chunk, dict(specs[candidate])))
    return jobs


def candidate_environment(spec: Mapping[str, Any]) -> dict[str, str]:
    env = os.environ.copy()
    for name, value in (spec.get("env") or {}).items():
        if value is None:
            env.pop(name, None)
        elif isinstance(value, bool):
            env[name] = "1" if value else "0"
        else:
            env[name] = str(value)
    return env


def child_stem(candidate: str, chunk_frames: int, tag: str) -> str:
    return f"{candidate}__k{chunk_frames}__{tag}"


def child_command(
    args: argparse.Namespace,
    candidate: str,
    chunk_frames: int,
    spec: Mapping[str, Any],
    cache_dir: Path,
    report_path: Path,
) -> list[str]:
    command = [
        args.python,
        "-I",
        "-B",
        "-X",
        "utf8",
        str(Path(__file__).resolve()),
        "--_worker",
        "--candidate",
        candidate,
        "--candidate-spec-json",
        json.dumps(spec, ensure_ascii=False, separators=(",", ":")),
        "--chunk-frames",
        str(chunk_frames),
        "--candidates-file",
        str(Path(args.candidates_file).resolve()) if args.candidates_file else "",
        "--cache-dir",
        str(cache_dir),
        "--report",
        str(report_path),
        "--text",
        args.text,
        "--language",
        args.language,
        "--seed",
        str(args.seed),
        "--max-new-tokens",
        str(args.max_new_tokens),
        "--rounds",
        str(args.rounds),
        "--warmup",
        str(args.warmup),
        "--timed",
        str(args.timed),
        "--playback-rate",
        str(args.playback_rate),
        "--audible-dbfs",
        str(args.audible_dbfs),
        "--asr-python",
        args.asr_python,
        "--asr-model-dir",
        args.asr_model_dir,
        "--asr-sample",
        args.asr_sample,
        "--asr-interval",
        str(args.asr_interval),
        "--asr-warmups",
        str(args.asr_warmups),
        "--asr-tts-runs",
        str(args.asr_tts_runs),
        "--asr-load-timeout",
        str(args.asr_load_timeout),
        "--asr-session-timeout",
        str(args.asr_session_timeout),
        "--genai-build",
        args.genai_build,
    ]
    for candidate_json in args.candidate_json:
        command.extend(("--candidate-json", candidate_json))
    if args.playback_device is not None:
        command.extend(("--playback-device", str(args.playback_device)))
    if args.asr_devices:
        command.extend(("--asr-devices", args.asr_devices))
    return command


SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "streaming_tts_benchmark.schema.json",
    "title": "Streaming TTS benchmark top-level report",
    "type": "object",
    "required": [
        "schema_version",
        "kind",
        "run_id",
        "tag",
        "status",
        "selection_eligible",
        "selection_gate",
        "protocol",
        "candidates",
    ],
    "properties": {
        "schema_version": {"const": 1},
        "kind": {"const": "streaming_tts_benchmark"},
        "run_id": {"type": "string"},
        "tag": {"type": "string"},
        "status": {
            "enum": ["planned", "dry_run", "running", "ok", "partial", "error", "interrupted"]
        },
        "selection_eligible": {"type": ["boolean", "null"]},
        "selection_gate": {"type": ["object", "null"]},
        "protocol": {
            "type": "object",
            "additionalProperties": True,
            "description": "Process/cache isolation, repeated-run counts, playback and ASR protocol.",
        },
        "candidates": {
            "type": "array",
            "items": {
                "type": "object",
                "required": [
                    "candidate",
                    "chunk_frames",
                    "status",
                    "selection_eligible",
                    "cache_dir",
                    "command",
                ],
                "properties": {
                    "candidate": {"type": "string"},
                    "chunk_frames": {"type": "integer", "minimum": 1},
                    "status": {"type": "string"},
                    "selection_eligible": {"type": ["boolean", "null"]},
                    "cache_dir": {"type": "string"},
                    "report_path": {"type": ["string", "null"]},
                    "log_path": {"type": ["string", "null"]},
                    "command": {"type": "array", "items": {"type": "string"}},
                    "returncode": {"type": ["integer", "null"]},
                    "duration_seconds": {"type": ["number", "null"]},
                    "child": {"type": ["object", "null"]},
                },
            },
        },
    },
}

WORKER_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "streaming_tts_candidate.schema.json",
    "title": "Streaming TTS candidate report",
    "type": "object",
    "required": [
        "schema_version",
        "kind",
        "status",
        "selection_eligible",
        "selection_gate",
        "candidate",
        "chunk_frames",
        "protocol",
        "cold_load",
        "warmups",
        "baseline_timed",
        "summary",
    ],
    "properties": {
        "schema_version": {"const": 1},
        "kind": {"const": "streaming_tts_candidate"},
        "status": {"enum": ["initializing", "warming", "asr", "ok", "partial", "error"]},
        "selection_eligible": {"type": ["boolean", "null"]},
        "selection_gate": {"type": ["object", "null"]},
        "candidate": {"type": "string"},
        "chunk_frames": {"enum": [4, 8]},
        "protocol": {"type": "object", "additionalProperties": True},
        "cold_load": {
            "type": "object",
            "required": [
                "setup_and_import_seconds",
                "construct_seconds",
                "process_to_ready_seconds",
                "cache_files_before",
                "cache_files_after_construct",
            ],
        },
        "actual_devices": {"type": ["object", "null"]},
        "warmups": {"type": "array", "items": {"$ref": "#/$defs/run"}},
        "baseline_timed": {"type": "array", "items": {"$ref": "#/$defs/run"}},
        "asr": {"type": "object", "additionalProperties": True},
        "summary": {
            "type": "object",
            "properties": {
                "baseline": {"type": "object"},
                "baseline_realtime_gate": {"type": "object"},
                "warmups": {"type": "object"},
                "asr_conditions": {"type": "array"},
            },
        },
        "error": {"type": ["string", "null"]},
    },
    "$defs": {
        "bucket": {
            "type": "object",
            "required": ["count", "p50", "p95", "mean", "min", "max"],
        },
        "block": {
            "type": "object",
            "required": [
                "index",
                "arrival_perf_ns",
                "arrival_seconds",
                "samples",
                "cumulative_samples",
                "underrun_before_seconds",
            ],
        },
        "run": {
            "type": "object",
            "required": [
                "label",
                "status",
                "run_started_epoch_ns",
                "run_finished_epoch_ns",
                "generate_seconds",
                "audio_samples",
                "audio_seconds",
                "rtf",
                "first_block_seconds",
                "first_audible",
                "callback_intervals",
                "stop_reason",
                "reported_samples",
                "reported_codec_frames",
                "inferred_codec_frames",
                "sample_frame_match",
                "playback",
                "blocks",
            ],
            "properties": {
                "first_audible": {
                    "type": ["object", "null"],
                    "required": ["block_index", "global_sample", "playback_seconds"],
                },
                "playback": {
                    "type": "object",
                    "required": [
                        "underrun_count",
                        "total_underrun_seconds",
                        "max_underrun_seconds",
                        "underrun_intervals",
                    ],
                },
                "blocks": {"type": "array", "items": {"$ref": "#/$defs/block"}},
            },
        },
    },
}


def child_summary(report: Mapping[str, Any]) -> dict[str, Any]:
    keys = (
        "status",
        "candidate",
        "chunk_frames",
        "pid",
        "cache_dir",
        "cold_load",
        "actual_devices",
        "selection_eligible",
        "selection_gate",
        "summary",
        "asr",
        "error",
    )
    return {key: report.get(key) for key in keys}


def build_top_report(
    args: argparse.Namespace,
    jobs: Sequence[tuple[str, int, dict[str, Any]]],
    run_id: str,
    cache_root: Path,
    out_dir: Path,
) -> tuple[dict[str, Any], list[Path]]:
    report: dict[str, Any] = {
        "schema_version": 1,
        "kind": "streaming_tts_benchmark",
        "run_id": run_id,
        "tag": args.tag,
        "status": "planned" if args.dry_run else "running",
        "selection_eligible": None,
        "selection_gate": None,
        "started_utc": utc_now(),
        "completed_utc": None,
        "python_executable": args.python,
        "candidates_file": (
            str(Path(args.candidates_file).resolve()) if args.candidates_file else None
        ),
        "out_dir": str(out_dir),
        "cache_root": str(cache_root),
        "protocol": {
            "process_per_candidate_chunk": True,
            "cache_per_candidate_chunk": True,
            "cold_load_separate_from_warmup": True,
            "rounds": args.rounds,
            "warmup_per_round": args.warmup,
            "timed_per_round": args.timed,
            "chunk_frames": sorted({job[1] for job in jobs}),
            "sample_rate": args.playback_rate,
            "audible_threshold_dbfs": args.audible_dbfs,
            "virtual_playback": "consume immediately at first block arrival",
            "playback_backend": "windows_waveout" if args.playback_device is not None else "virtual_time_model",
            "playback_device": args.playback_device,
            "asr_devices": parse_csv(args.asr_devices) if args.asr_devices else [],
            "asr_tts_runs_per_device": args.asr_tts_runs if args.asr_devices else 0,
            "asr_interval_seconds": args.asr_interval if args.asr_devices else None,
            "asr_isolated_process": True,
            "asr_stock_openvino_pre": True,
            "candidate_genai_build": args.genai_build,
            "status_semantics": (
                "status is measurement lifecycle; selection_eligible is the gate result"
            ),
        },
        "candidates": [],
    }
    report_paths: list[Path] = []
    for candidate, chunk_frames, spec in jobs:
        stem = child_stem(candidate, chunk_frames, args.tag)
        child_report = out_dir / f"{stem}.json"
        log_path = out_dir / f"{stem}.log"
        asr_cache_root = cache_root / candidate / f"k{chunk_frames}" / "asr"
        report["candidates"].append(
            {
                "candidate": candidate,
                "chunk_frames": chunk_frames,
                "status": "planned" if args.dry_run else "pending",
                "selection_eligible": None,
                "device": spec["device"],
                "devices": spec["devices"],
                "candidate_env_names": sorted((spec.get("env") or {}).keys()),
                "cache_dir": str(cache_root / candidate / f"k{chunk_frames}" / "tts"),
                "asr_cache_root": str(asr_cache_root),
                "report_path": str(child_report),
                "log_path": str(log_path),
                "command": child_command(
                    args,
                    candidate,
                    chunk_frames,
                    spec,
                    cache_root / candidate / f"k{chunk_frames}" / "tts",
                    child_report,
                ),
                "returncode": None,
                "duration_seconds": None,
                "child": None,
            }
        )
        report_paths.extend((child_report, log_path))
    return report, report_paths


def run_orchestrator(args: argparse.Namespace) -> int:
    specs = load_candidate_specs(args)
    jobs = expand_jobs(args, specs)
    if args.rounds < 1 or args.warmup < 0 or args.timed < 1:
        raise ValueError("require rounds>=1, warmup>=0, timed>=1")
    if args.asr_devices:
        devices = parse_csv(args.asr_devices)
        invalid = [device for device in devices if device.upper() not in {"GPU", "NPU"}]
        if invalid:
            raise ValueError(f"ASR devices must be GPU or NPU: {invalid}")
        args.asr_devices = ",".join(device.upper() for device in devices)
        if args.asr_tts_runs < 1:
            raise ValueError("ASR concurrency requires --asr-tts-runs >= 1")
    if not math.isclose(args.asr_interval, ASR_INTERVAL_SECONDS, abs_tol=1e-12):
        raise ValueError(f"ASR interval must be fixed at {ASR_INTERVAL_SECONDS:.1f}s")

    out_dir = Path(args.out_dir).expanduser().resolve()
    timestamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = timestamp + "-" + secrets.token_hex(4)
    cache_root = Path(args.cache_root).expanduser().resolve() / args.tag / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / f"streaming_{args.tag}.json"
    report, generated_paths = build_top_report(args, jobs, run_id, cache_root, out_dir)
    existing = [path for path in [report_path, *generated_paths] if path.exists()]
    if existing and not args.overwrite:
        rendered = "\n".join(str(path) for path in existing)
        raise ValueError(
            "refusing to overwrite existing evidence; choose a new --tag/--out-dir "
            f"or pass --overwrite:\n{rendered}"
        )
    atomic_write_json(report_path, report)
    if args.dry_run:
        report["status"] = "dry_run"
        report["completed_utc"] = utc_now()
        atomic_write_json(report_path, report)
        print(report_path)
        return 0

    failure_seen = False
    try:
        for entry, (_, _, spec) in zip(report["candidates"], jobs):
            if failure_seen and args.stop_on_error:
                entry["status"] = "skipped"
                continue
            entry["status"] = "running"
            atomic_write_json(report_path, report)
            log_path = Path(entry["log_path"])
            log_path.parent.mkdir(parents=True, exist_ok=True)
            started = time.perf_counter()
            env = candidate_environment(spec)
            try:
                with log_path.open("w", encoding="utf-8", errors="replace") as log:
                    completed = subprocess.run(
                        entry["command"],
                        cwd=ROOT,
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=False,
                    )
            except OSError as exc:
                entry["status"] = "error"
                entry["launch_error"] = error_text(exc)
                entry["duration_seconds"] = time.perf_counter() - started
                failure_seen = True
                atomic_write_json(report_path, report)
                continue
            entry["duration_seconds"] = time.perf_counter() - started
            entry["returncode"] = completed.returncode
            child_report = None
            child_path = Path(entry["report_path"])
            if child_path.exists():
                try:
                    parsed = json.loads(child_path.read_text(encoding="utf-8"))
                    if isinstance(parsed, dict):
                        child_report = parsed
                        entry["child"] = child_summary(child_report)
                        entry["selection_eligible"] = child_report.get(
                            "selection_eligible"
                        )
                except Exception as exc:  # noqa: BLE001
                    entry["report_parse_error"] = error_text(exc)
            ok = bool(
                completed.returncode == 0
                and child_report is not None
                and child_report.get("status") in {"ok", "partial"}
            )
            if completed.returncode == 0 and ok and child_report.get("status") == "ok":
                entry["status"] = "ok"
            elif completed.returncode == 0 and ok:
                entry["status"] = "partial"
            else:
                entry["status"] = "error"
            failure_seen = failure_seen or entry["status"] == "error"
            atomic_write_json(report_path, report)
            print(
                f"[{entry['candidate']} k={entry['chunk_frames']}] {entry['status']} "
                f"rc={completed.returncode} elapsed={entry['duration_seconds']:.1f}s",
                flush=True,
            )
    except KeyboardInterrupt:
        report["status"] = "interrupted"
        report["completed_utc"] = utc_now()
        atomic_write_json(report_path, report)
        raise

    statuses = [entry["status"] for entry in report["candidates"]]
    report["status"] = (
        "ok"
        if all(status == "ok" for status in statuses)
        else "partial"
        if any(status in {"ok", "partial"} for status in statuses)
        else "error"
    )
    report["selection_eligible"] = bool(
        report["status"] == "ok"
        and all(
            entry.get("selection_eligible") is True
            for entry in report["candidates"]
        )
    )
    report["selection_gate"] = {
        "passed": report["selection_eligible"],
        "measurement_completed": report["status"] == "ok",
        "status_semantics": (
            "status=ok means every requested measurement completed; "
            "selection_eligible combines each candidate gate"
        ),
        "candidates": [
            {
                "candidate": entry["candidate"],
                "chunk_frames": entry["chunk_frames"],
                "status": entry["status"],
                "selection_eligible": entry.get("selection_eligible"),
            }
            for entry in report["candidates"]
        ],
    }
    report["completed_utc"] = utc_now()
    atomic_write_json(report_path, report)
    print(report_path)
    return 0 if report["selection_eligible"] is True else 1


def build_model_properties(spec: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    properties: dict[str, dict[str, Any]] = {}
    for role, device in (spec.get("devices") or {}).items():
        properties.setdefault(str(role), {})["TTS_DEVICE"] = str(device)
    for role, additions in (spec.get("role_props") or {}).items():
        if not isinstance(additions, Mapping):
            raise ValueError(f"role_props[{role!r}] must be an object")
        properties.setdefault(str(role), {}).update(jsonable(additions))
    if spec.get("decoder_chunk") is not None:
        properties.setdefault("codec_decoder", {})["TTS_DECODER_CHUNK"] = int(
            spec["decoder_chunk"]
        )
    return properties


def substitute_constructor_value(
    value: Any,
    *,
    model_dir: Path,
    cache_dir: Path,
    chunk_frames: int,
    spec: Mapping[str, Any],
) -> Any:
    replacements = {
        "$model_dir": str(model_dir),
        "$cache_dir": str(cache_dir),
        "$chunk_frames": chunk_frames,
        "$pid": os.getpid(),
        "$device": spec["device"],
        "$devices": dict(spec.get("devices") or {}),
        "$model_properties": build_model_properties(spec),
    }
    if isinstance(value, str) and value in replacements:
        return replacements[value]
    if isinstance(value, list):
        return [
            substitute_constructor_value(
                item,
                model_dir=model_dir,
                cache_dir=cache_dir,
                chunk_frames=chunk_frames,
                spec=spec,
            )
            for item in value
        ]
    if isinstance(value, Mapping):
        return {
            key: substitute_constructor_value(
                item,
                model_dir=model_dir,
                cache_dir=cache_dir,
                chunk_frames=chunk_frames,
                spec=spec,
            )
            for key, item in value.items()
        }
    return value


def construct_streaming_tts(
    streaming_class: Any,
    spec: Mapping[str, Any],
    *,
    chunk_frames: int,
    cache_dir: Path,
) -> tuple[Any, dict[str, Any]]:
    model_dir = Path(
        str(spec.get("model_dir", DEFAULT_MODEL_DIR))
    ).expanduser().resolve()
    explicit = spec.get("streaming_constructor")
    if explicit is not None:
        if not isinstance(explicit, Mapping):
            raise ValueError("streaming_constructor must be an object")
        args = substitute_constructor_value(
            list(explicit.get("args") or []),
            model_dir=model_dir,
            cache_dir=cache_dir,
            chunk_frames=chunk_frames,
            spec=spec,
        )
        kwargs = substitute_constructor_value(
            dict(explicit.get("kwargs") or {}),
            model_dir=model_dir,
            cache_dir=cache_dir,
            chunk_frames=chunk_frames,
            spec=spec,
        )
        signature_kind = "explicit"
    else:
        devices = dict(spec.get("devices") or {})
        decoder_device = str(devices.get("codec_decoder", spec["device"])).upper()
        pipeline_cache = cache_dir / "pipeline"
        decoder_cache = cache_dir / "decoder"
        pipeline_properties = dict(spec.get("pipeline_properties") or {})
        model_properties = build_model_properties(spec)
        if model_properties:
            configured = pipeline_properties.get("MODEL_PROPERTIES", {})
            if not isinstance(configured, Mapping):
                raise ValueError("candidate pipeline_properties.MODEL_PROPERTIES must be an object")
            merged_model_properties = {
                str(role): dict(values)
                for role, values in model_properties.items()
            }
            for role, values in configured.items():
                if not isinstance(values, Mapping):
                    raise ValueError(
                        f"candidate MODEL_PROPERTIES[{role!r}] must be an object"
                    )
                merged_model_properties.setdefault(str(role), {}).update(jsonable(values))
            pipeline_properties["MODEL_PROPERTIES"] = merged_model_properties
        decoder_properties = dict(spec.get("decoder_properties") or {})
        proposed: dict[str, Any] = {
            "model_dir": str(model_dir),
            "device": spec["device"],
            "decoder_device": decoder_device,
            "cache_dir": str(pipeline_cache),
            "decoder_cache_dir": str(decoder_cache),
            "chunk_frames": chunk_frames,
            "native_chunk_frames": chunk_frames,
            "left_context_frames": int(spec.get("left_context_frames", 96)),
            "right_context_frames": int(spec.get("right_context_frames", 2)),
            "queue_maxsize": int(spec.get("queue_maxsize", 32)),
            "decoder_static_length": spec.get("decoder_static_length"),
            "pipeline_properties": pipeline_properties,
            "decoder_properties": decoder_properties,
            "generation_config_overrides": spec.get("generation_config_overrides") or {},
            "reference_audio": spec.get("reference_audio") or spec.get("ref_audio"),
            "reference_text": spec.get("reference_text") or spec.get("ref_text"),
            "prepare": bool(spec.get("prepare", True)),
            "pipeline_factory": spec.get("pipeline_factory"),
            "decoder_factory": spec.get("decoder_factory"),
            "devices": dict(spec.get("devices") or {}),
            "component_devices": dict(spec.get("devices") or {}),
            "roles": dict(spec.get("roles") or spec.get("devices") or {}),
            "model_properties": model_properties,
            "role_props": jsonable(spec.get("role_props") or {}),
            "decoder_chunk": spec.get("decoder_chunk"),
            "local_genai": bool(spec.get("local_genai", True)),
        }
        explicit_kwargs = jsonable(spec.get("constructor_kwargs") or {})
        if not isinstance(explicit_kwargs, dict):
            raise ValueError("constructor_kwargs must be an object")
        proposed.update(explicit_kwargs)
        signature = inspect.signature(streaming_class)
        parameters = signature.parameters
        args = []
        kwargs = {}
        for name, parameter in parameters.items():
            if name in {"self", "cls"}:
                continue
            if parameter.kind is inspect.Parameter.VAR_POSITIONAL:
                continue
            if parameter.kind is inspect.Parameter.VAR_KEYWORD:
                continue
            if name in proposed:
                candidate_value = proposed[name]
                if candidate_value is not None:
                    kwargs[name] = candidate_value
            elif parameter.default is inspect.Parameter.empty:
                raise ValueError(
                    f"cannot infer required StreamingTTS parameter {name!r}; "
                    "set candidate.streaming_constructor.args/kwargs"
                )
        signature_kind = "signature"
    tts = streaming_class(*args, **kwargs)
    return tts, {
        "mode": signature_kind,
        "args": jsonable(args),
        "kwargs": jsonable(kwargs),
        "model_dir": str(model_dir),
    }


def import_streaming_tts(spec: Mapping[str, Any]) -> tuple[Any, dict[str, Any]]:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    setup_record: dict[str, Any] = {"local_runtime_setup": False}
    if spec.get("setup_local_genai", True):
        if "openvino_genai" in sys.modules:
            raise RuntimeError(
                "openvino_genai was imported before the candidate build path was installed"
            )
        synthesize = importlib.import_module("synthesize_ov")
        setup = getattr(synthesize, "setup_local_genai", None)
        if not callable(setup):
            raise RuntimeError("synthesize_ov.setup_local_genai is unavailable")
        started = time.perf_counter()
        setup()
        setup_record["local_runtime_setup"] = True
        setup_record["setup_seconds"] = time.perf_counter() - started
    build_value = spec.get("genai_build_dir")
    if build_value and str(build_value).lower() not in {"none", "false", "0"}:
        build_path = Path(str(build_value)).expanduser().resolve()
        package_path = (
            build_path if build_path.name == "openvino_genai" else build_path / "openvino_genai"
        )
        if not (package_path / "__init__.py").is_file():
            raise FileNotFoundError(
                f"candidate GenAI package not found at {package_path}"
            )
        sys.path.insert(0, str(package_path.parent))
        genai_started = time.perf_counter()
        genai = importlib.import_module("openvino_genai")
        genai_seconds = time.perf_counter() - genai_started
        module_file = Path(str(getattr(genai, "__file__", ""))).resolve()
        if package_path not in module_file.parents:
            raise RuntimeError(
                f"candidate GenAI import resolved to {module_file}, expected below {package_path}"
            )
        native_available = hasattr(getattr(genai, "Text2SpeechPipeline", None), "generate_codec_stream")
        if not native_available:
            raise RuntimeError(
                f"candidate GenAI at {module_file} has no Text2SpeechPipeline.generate_codec_stream"
            )
        setup_record.update(
            {
                "candidate_genai_build": str(build_path),
                "candidate_genai_package": str(package_path),
                "candidate_genai_module": str(module_file),
                "candidate_genai_import_seconds": genai_seconds,
                "native_codec_stream": True,
            }
        )
    module_name = str(spec.get("streaming_module", "streaming_tts"))
    importlib.invalidate_caches()
    started = time.perf_counter()
    module = importlib.import_module(module_name)
    import_seconds = time.perf_counter() - started
    streaming_class = getattr(module, "StreamingTTS", None)
    if not callable(streaming_class):
        raise RuntimeError(f"{module_name}.StreamingTTS is unavailable")
    setup_record.update(
        {
            "module": module_name,
            "module_file": str(getattr(module, "__file__", "")),
            "import_seconds": import_seconds,
            "candidate_genai_import_seconds": setup_record.get(
                "candidate_genai_import_seconds", 0.0
            ),
        }
    )
    return streaming_class, setup_record


def cache_file_count(path: Path) -> int:
    try:
        return sum(1 for item in path.rglob("*") if item.is_file())
    except OSError:
        return 0


def actual_device_record(tts: Any, spec: Mapping[str, Any]) -> dict[str, Any]:
    record: dict[str, Any] = {
        "requested": dict(spec.get("devices") or {}),
        "primary_device": spec.get("device"),
        "evidence_scope": {
            "decoder_execution_devices": "queried from decoder infer requests",
            "talker_and_code_predictor": (
                "requires per-request component_perf stages; wrapper attributes alone are insufficient"
            ),
        },
        "wrapper_attributes": {},
        "openvino": {},
    }
    for attribute in (
        "device",
        "decoder_device",
        "resolved_devices",
        "device_report",
        "devices",
        "component_devices",
        "config",
    ):
        value = getattr(tts, attribute, None)
        if value is not None:
            record["wrapper_attributes"][attribute] = jsonable(value)
    decoder = getattr(tts, "_decoder", None)
    requests = getattr(decoder, "_requests", {})
    record["decoder_execution_devices"] = {}
    for window, request in requests.items():
        try:
            devices = request.get_compiled_model().get_property("EXECUTION_DEVICES")
            record["decoder_execution_devices"][str(window)] = jsonable(devices)
        except Exception as exc:  # retain failures rather than guessing
            record["decoder_execution_devices"][str(window)] = {"error": error_text(exc)}
    try:
        import openvino as ov

        core = ov.Core()
        record["openvino"]["version"] = str(ov.__version__)
        record["openvino"]["available_devices"] = list(core.available_devices)
        for device in sorted(set((spec.get("devices") or {}).values())):
            details: dict[str, Any] = {}
            for property_name in ("FULL_DEVICE_NAME", "DEVICE_ARCHITECTURE"):
                try:
                    details[property_name.lower()] = str(
                        core.get_property(device, property_name)
                    )
                except Exception as exc:  # noqa: BLE001
                    details[f"{property_name.lower()}_error"] = error_text(exc)
            record["openvino"][device] = details
    except Exception as exc:  # noqa: BLE001
        record["openvino"]["error"] = error_text(exc)
    return record


def _device_roots(value: Any) -> set[str]:
    if value is None:
        return set()
    if isinstance(value, str):
        values = [value]
    elif isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        values = [str(item) for item in value]
    else:
        values = [str(value)]
    roots: set[str] = set()
    for item in values:
        for token in re.split(r"[,;\s]+", item.strip().strip("[]")):
            token = token.strip().strip("[]")
            if token:
                match = re.fullmatch(r"(CPU|GPU|NPU)(?:\.\d+)?", token, re.IGNORECASE)
                # NPU/NPU.0 and GPU/GPU.0 are aliases of one known class.
                # Preserve malformed or unknown tokens so they can never match
                # a requested CPU/GPU/NPU role by accident.
                roots.add(match.group(1).upper() if match else f"UNKNOWN:{token.upper()}")
    return roots


def component_requested_device(spec: Mapping[str, Any], role: str) -> str:
    devices = dict(spec.get("devices") or {})
    if role in devices:
        return str(devices[role]).upper()
    return str(spec.get("device") or "CPU").upper()


def stage_execution_device_evidence(
    component_perf: Mapping[str, Any],
    role: str,
    stage_name: str,
) -> dict[str, Any]:
    """Read compiled-model evidence from the agreed top-level perf field.

    The GenAI perf JSON is expected to contain::

        "execution_devices": {
            "talker_model": ["NPU"],
            "code_predictor_model": ["NPU"]
        }

    ``stages.*.device`` is intentionally ignored here because current GenAI
    instrumentation records the requested target in that field.
    """
    top_level = component_perf.get("execution_devices")
    if not isinstance(top_level, Mapping):
        return {"devices": None, "source": None, "error": "top-level execution_devices missing"}
    raw = top_level.get(role)
    source = f"execution_devices.{role}"
    if raw is None:
        raw = top_level.get(stage_name)
        source = f"execution_devices.{stage_name}"
    errors = component_perf.get("execution_device_errors")
    query_error = errors.get(role) if isinstance(errors, Mapping) else None
    if isinstance(raw, Mapping):
        query_error = raw.get("error", query_error)
        raw = raw.get("execution_devices")
    return {
        "devices": raw,
        "source": source if raw is not None else None,
        "error": query_error,
    }


def component_device_evidence(
    component_perf: Mapping[str, Any] | None,
    spec: Mapping[str, Any],
    *,
    component_perf_error: str | None = None,
) -> dict[str, Any]:
    stages = component_perf.get("stages") if isinstance(component_perf, Mapping) else None
    if not isinstance(stages, Mapping):
        stages = {}
    evidence: dict[str, Any] = {
        "source": "per-request component_perf",
        "perf_device_semantics": (
            "stage.device is an instrumented requested target, not proof of actual execution"
        ),
        "component_perf_error": component_perf_error,
        "execution_devices_reported": jsonable(
            component_perf.get("execution_devices")
            if isinstance(component_perf, Mapping)
            else None
        ),
        "execution_device_errors_reported": jsonable(
            component_perf.get("execution_device_errors")
            if isinstance(component_perf, Mapping)
            else None
        ),
        "required_stages": {},
        "errors": [],
    }
    if component_perf_error:
        evidence["errors"].append("component_perf could not be read")
    for stage_name, role in TTS_DEVICE_STAGE_EXPECTATIONS:
        expected = component_requested_device(spec, role)
        raw_stage = stages.get(stage_name)
        stage = raw_stage if isinstance(raw_stage, Mapping) else {}
        reported_target = stage.get("device")
        reported_roots = _device_roots(reported_target)
        actual_evidence = stage_execution_device_evidence(
            component_perf if isinstance(component_perf, Mapping) else {},
            role,
            stage_name,
        )
        actual = actual_evidence["devices"]
        actual_source = actual_evidence["source"]
        actual_error = actual_evidence["error"]
        actual_roots = _device_roots(actual)
        calls = stage.get("calls")
        reasons: list[str] = []
        if not stage:
            reasons.append("stage missing")
        if not reported_roots:
            reasons.append("requested-target device missing")
        elif reported_roots != {expected}:
            reasons.append("reported target device mismatch")
        if not actual_roots:
            reasons.append(
                "actual EXECUTION_DEVICES missing; stage.device is requested target only"
            )
        elif actual_roots != {expected}:
            reasons.append("actual execution device mismatch")
        try:
            if calls is None or int(calls) <= 0:
                reasons.append("no executed calls reported")
        except (TypeError, ValueError):
            reasons.append("invalid call count")
        stage_passed = not reasons
        evidence["required_stages"][stage_name] = {
            "requested": expected,
            "reported_target_device": jsonable(reported_target),
            "reported_target_device_roots": sorted(reported_roots),
            "reported_target_matches_requested": reported_roots == {expected},
            "actual_execution_devices": jsonable(actual),
            "actual_execution_device_roots": sorted(actual_roots),
            "actual_execution_evidence_source": actual_source,
            "actual_execution_verified": bool(actual_roots == {expected}),
            "actual_execution_query_error": actual_error,
            "calls": jsonable(calls),
            "passed": stage_passed,
            "reasons": reasons,
        }
        if not stage_passed:
            evidence["errors"].append(f"{stage_name}: {', '.join(reasons)}")
    optional_expectations = {
        "code_predictor_prefill2_model": "code_predictor_model",
    }
    reported_execution = (
        component_perf.get("execution_devices")
        if isinstance(component_perf, Mapping)
        else None
    )
    evidence["optional_stages"] = {}
    if isinstance(reported_execution, Mapping):
        for optional_name, role in optional_expectations.items():
            if optional_name not in reported_execution:
                continue
            expected = component_requested_device(spec, role)
            optional_actual = stage_execution_device_evidence(
                component_perf if isinstance(component_perf, Mapping) else {},
                optional_name,
                optional_name,
            )
            observed_roots = _device_roots(optional_actual["devices"])
            reasons = []
            if not observed_roots:
                reasons.append("actual EXECUTION_DEVICES missing")
            elif observed_roots != {expected}:
                reasons.append("actual execution device mismatch")
            passed = not reasons
            evidence["optional_stages"][optional_name] = {
                "requested": expected,
                "actual_execution_devices": jsonable(optional_actual["devices"]),
                "actual_execution_device_roots": sorted(observed_roots),
                "actual_execution_query_error": optional_actual["error"],
                "passed": passed,
                "reasons": reasons,
            }
            if not passed:
                evidence["errors"].append(
                    f"{optional_name}: {', '.join(reasons)}"
                )
    evidence["passed"] = not evidence["errors"]
    return evidence


def tts_component_device_gate(runs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    failures: list[dict[str, Any]] = []
    required_runs = 0
    for run in runs:
        required_runs += 1
        evidence = run.get("component_device_evidence")
        if not isinstance(evidence, Mapping) or evidence.get("passed") is not True:
            failures.append(
                {
                    "label": run.get("label"),
                    "round": run.get("round"),
                    "sequence_index": run.get("sequence_index"),
                    "evidence": jsonable(evidence),
                }
            )
    return {
        "passed": required_runs > 0 and not failures,
        "required_stages": [name for name, _ in TTS_DEVICE_STAGE_EXPECTATIONS],
        "checked_run_count": required_runs,
        "failed_run_count": len(failures),
        "failures": failures,
    }


def decoder_execution_device_gate(
    actual_devices: Mapping[str, Any] | None,
    spec: Mapping[str, Any],
) -> dict[str, Any]:
    record = actual_devices if isinstance(actual_devices, Mapping) else {}
    requests = record.get("decoder_execution_devices")
    if not isinstance(requests, Mapping):
        requests = {}
    expected = str(
        (spec.get("devices") or {}).get("codec_decoder", spec.get("device") or "CPU")
    ).upper()
    windows: dict[str, Any] = {}
    failures: list[str] = []
    for window, raw in requests.items():
        observed_roots = _device_roots(raw)
        reasons: list[str] = []
        if isinstance(raw, Mapping) and raw.get("error"):
            reasons.append("compiled-model query error")
        if not observed_roots:
            reasons.append("execution devices missing")
        elif observed_roots != {expected}:
            reasons.append("execution device mismatch")
        passed = not reasons
        windows[str(window)] = {
            "requested": expected,
            "execution_devices": jsonable(raw),
            "execution_device_roots": sorted(observed_roots),
            "verified_from": "decoder request.get_compiled_model().get_property(EXECUTION_DEVICES)",
            "passed": passed,
            "reasons": reasons,
        }
        if not passed:
            failures.append(f"window {window}: {', '.join(reasons)}")
    if not windows:
        failures.append("decoder compiled-model evidence missing")
    return {
        "passed": not failures,
        "requested": expected,
        "windows": windows,
        "failures": failures,
    }


def _reported_integer(result: Any, names: Sequence[str]) -> int | None:
    value = value_from(result, names, None)
    if value is None:
        return None
    try:
        return int(value.item() if callable(getattr(value, "item", None)) else value)
    except (TypeError, ValueError, OverflowError):
        return None


def run_streaming_request(
    tts: Any,
    *,
    text: str,
    language: str,
    seed: int,
    max_new_tokens: int,
    playback_rate: int,
    audible_dbfs: float,
    playback_device: int | None = None,
) -> dict[str, Any]:
    if int(playback_rate) != PLAYBACK_RATE:
        raise ValueError(
            f"streaming PCM playback rate must be fixed at {PLAYBACK_RATE} Hz; "
            f"got {playback_rate}"
        )
    import numpy as np

    player = None
    if playback_device is not None:
        benchmark_dir = str(ROOT / "benchmark")
        if benchmark_dir not in sys.path:
            sys.path.insert(0, benchmark_dir)
        from windows_pcm_player import WindowsPCMPlayer

        # Open the device before timing the request; the consumer stays ready
        # and submits the first block immediately when the callback receives it.
        player = WindowsPCMPlayer(playback_device, origin_ns=0)
    threshold = 10.0 ** (float(audible_dbfs) / 20.0)
    digest = hashlib.sha256()
    blocks: list[dict[str, Any]] = []
    underrun_intervals: list[dict[str, float]] = []
    total_samples = 0
    peak_abs = 0.0
    square_sum = 0.0
    nonfinite_samples = 0
    wrong_dtype_blocks = 0
    wrong_shape_blocks = 0
    empty_blocks = 0
    first_audible: dict[str, Any] | None = None
    playback_start_seconds: float | None = None
    virtual_play_until_seconds: float | None = None
    previous_arrival_seconds: float | None = None
    run_started_perf_ns = time.perf_counter_ns()
    run_started_epoch_ns = time.time_ns()
    if player is not None:
        player.origin_ns = run_started_perf_ns

    def callback(pcm: Any, *meta: Any) -> bool:
        nonlocal total_samples
        nonlocal peak_abs
        nonlocal square_sum
        nonlocal nonfinite_samples
        nonlocal wrong_dtype_blocks
        nonlocal wrong_shape_blocks
        nonlocal empty_blocks
        nonlocal first_audible
        nonlocal playback_start_seconds
        nonlocal virtual_play_until_seconds
        nonlocal previous_arrival_seconds

        arrival_perf_ns = time.perf_counter_ns()
        arrival_seconds = (arrival_perf_ns - run_started_perf_ns) / 1e9
        array = np.asarray(pcm)
        if array.dtype != np.float32:
            wrong_dtype_blocks += 1
            raise TypeError(f"on_pcm must receive float32, got {array.dtype}")
        if array.ndim != 1:
            wrong_shape_blocks += 1
            raise ValueError(f"on_pcm must receive mono PCM shaped (n,), got {array.shape}")
        if array.size == 0:
            empty_blocks += 1
        finite = np.isfinite(array)
        if not bool(finite.all()):
            nonfinite_samples += int(array.size - np.count_nonzero(finite))
            raise ValueError("on_pcm delivered non-finite samples")
        if array.size:
            absolute = np.abs(array)
            block_peak = float(absolute.max())
            peak_abs = max(peak_abs, block_peak)
            square_sum += float(np.square(array, dtype=np.float64).sum())
            digest.update(np.ascontiguousarray(array, dtype="<f4").tobytes())
            audible_indices = np.flatnonzero(absolute >= threshold)
            local_audible = int(audible_indices[0]) if audible_indices.size else None
        else:
            block_peak = 0.0
            local_audible = None

        samples = int(array.size)
        audio_start_seconds = total_samples / playback_rate
        cumulative_before = total_samples
        total_samples += samples
        audio_duration = samples / playback_rate
        underrun_before_seconds = 0.0
        if playback_start_seconds is None:
            playback_start_seconds = arrival_seconds
            block_play_start = arrival_seconds
        else:
            assert virtual_play_until_seconds is not None
            if arrival_seconds > virtual_play_until_seconds:
                underrun_before_seconds = arrival_seconds - virtual_play_until_seconds
                underrun_intervals.append(
                    {
                        "start_seconds": virtual_play_until_seconds,
                        "end_seconds": arrival_seconds,
                        "duration_seconds": underrun_before_seconds,
                    }
                )
            block_play_start = max(virtual_play_until_seconds, arrival_seconds)
        virtual_play_until_seconds = block_play_start + audio_duration
        interval_seconds = (
            None
            if previous_arrival_seconds is None
            else arrival_seconds - previous_arrival_seconds
        )
        previous_arrival_seconds = arrival_seconds
        block_record: dict[str, Any] = {
            "index": len(blocks),
            "arrival_perf_ns": arrival_perf_ns,
            "arrival_seconds": arrival_seconds,
            "interval_seconds": interval_seconds,
            "samples": samples,
            "audio_start_seconds": audio_start_seconds,
            "audio_duration_seconds": audio_duration,
            "cumulative_samples": total_samples,
            "peak_abs": block_peak,
            "contains_audible": local_audible is not None,
            "first_audible_local_sample": local_audible,
            "underrun_before_seconds": underrun_before_seconds,
            "virtual_buffer_after_seconds": max(
                0.0,
                (virtual_play_until_seconds or arrival_seconds) - arrival_seconds,
            ),
        }
        if meta:
            block_record["callback_extra"] = jsonable(list(meta))
        blocks.append(block_record)
        newly_audible_sample = None
        if first_audible is None and local_audible is not None:
            global_sample = cumulative_before + local_audible
            newly_audible_sample = global_sample
            audible_play = block_play_start + local_audible / playback_rate
            first_audible = {
                "block_index": block_record["index"],
                "arrival_seconds": arrival_seconds,
                "local_sample": local_audible,
                "global_sample": global_sample,
                "playback_seconds": audible_play,
                "threshold_dbfs": audible_dbfs,
                "threshold_amplitude": threshold,
            }
        if player is not None:
            player.submit(array, first_audible_sample=newly_audible_sample)
        return True

    error: str | None = None
    tb: str | None = None
    result: Any = None
    try:
        result = tts.generate_stream(
            text,
            callback,
            language=language,
            seed=seed,
            max_new_tokens=max_new_tokens,
        )
    except Exception as exc:  # noqa: BLE001
        error = error_text(exc)
        tb = traceback.format_exc()
    finally:
        finished_perf_ns = time.perf_counter_ns()
        finished_epoch_ns = time.time_ns()

    actual_playback = None
    if player is not None:
        try:
            actual_playback = player.finish()
        except Exception as exc:  # noqa: BLE001
            error = (error + "; " if error else "") + error_text(exc)
            tb = (tb or "") + traceback.format_exc()
        if actual_playback is not None and first_audible is not None:
            first_audible["virtual_playback_seconds"] = first_audible["playback_seconds"]
            first_audible["playback_seconds"] = actual_playback["first_audible_playback_seconds"]
            if first_audible["playback_seconds"] is None:
                error = (error + "; " if error else "") + "audio device did not report the first audible sample"

    wall_seconds = (finished_perf_ns - run_started_perf_ns) / 1e9
    if virtual_play_until_seconds is not None and wall_seconds > virtual_play_until_seconds:
        tail_gap = wall_seconds - virtual_play_until_seconds
        underrun_intervals.append(
            {
                "start_seconds": virtual_play_until_seconds,
                "end_seconds": wall_seconds,
                "duration_seconds": tail_gap,
            }
        )
        virtual_play_until_seconds = wall_seconds
    audio_seconds = total_samples / playback_rate
    intervals = [
        block["interval_seconds"]
        for block in blocks
        if block.get("interval_seconds") is not None
    ]
    reported_samples = _reported_integer(
        result,
        ("emitted_samples", "samples", "sample_count", "num_samples", "output_samples"),
    )
    reported_frames = _reported_integer(
        result,
        ("generated_frames", "codec_frames", "output_frames"),
    )
    stop_reason = value_from(result, ("stop_reason", "status"), None)
    if stop_reason is not None:
        stop_reason = str(stop_reason)
    inferred_frames = total_samples / SAMPLES_PER_CODEC_FRAME
    exact_inferred = (
        int(round(inferred_frames))
        if abs(inferred_frames - round(inferred_frames)) < 1e-9
        else None
    )
    sample_mismatch = reported_samples is not None and reported_samples != total_samples
    frame_mismatch = reported_frames is None or total_samples != reported_frames * SAMPLES_PER_CODEC_FRAME
    sample_count_error = None
    if sample_mismatch:
        sample_count_error = (
            f"generate_stream reported {reported_samples} samples but callback delivered "
            f"{total_samples}"
        )
    return {
        "status": "error" if error else "ok",
        "error": error,
        "traceback": tb,
        "run_started_epoch_ns": run_started_epoch_ns,
        "run_finished_epoch_ns": finished_epoch_ns,
        "generate_seconds": wall_seconds,
        "audio_samples": total_samples,
        "audio_seconds": audio_seconds,
        "rtf": wall_seconds / audio_seconds if audio_seconds else None,
        "callback_count": len(blocks),
        "empty_blocks": empty_blocks,
        "wrong_dtype_blocks": wrong_dtype_blocks,
        "wrong_shape_blocks": wrong_shape_blocks,
        "nonfinite_samples": nonfinite_samples,
        "first_block_seconds": blocks[0]["arrival_seconds"] if blocks else None,
        "first_block_samples": blocks[0]["samples"] if blocks else None,
        "first_audible": first_audible,
        "last_block_seconds": blocks[-1]["arrival_seconds"] if blocks else None,
        "callback_intervals": timing_summary(intervals),
        "peak_abs": peak_abs,
        "rms": math.sqrt(square_sum / total_samples) if total_samples else None,
        "pcm_float32_le_sha256": digest.hexdigest(),
        "sample_count_matches_result": None if reported_samples is None else not sample_mismatch,
        "sample_count_mismatch": sample_count_error,
        "sample_count_matches_frames": not frame_mismatch,
        "sample_frame_match": not frame_mismatch,
        "stop_reason": stop_reason,
        "reported_samples": reported_samples,
        "reported_codec_frames": reported_frames,
        "inferred_codec_frames": inferred_frames,
        "inferred_codec_frames_exact": exact_inferred,
        "samples_per_codec_frame": SAMPLES_PER_CODEC_FRAME,
        "result_metadata": result_metadata(result),
        "virtual_playback": {
            "sample_rate": playback_rate,
            "starts_immediately_at_first_block": True,
            "total_underrun_seconds": sum(
                item["duration_seconds"] for item in underrun_intervals
            ),
            "underrun_count": len(underrun_intervals),
            "max_underrun_seconds": (
                max(item["duration_seconds"] for item in underrun_intervals)
                if underrun_intervals
                else 0.0
            ),
            "underrun_intervals": underrun_intervals,
            "final_virtual_buffer_seconds": (
                max(0.0, (virtual_play_until_seconds or 0.0) - blocks[-1]["arrival_seconds"])
                if blocks
                else 0.0
            ),
        },
        "playback": actual_playback if actual_playback is not None else {
            "backend": "virtual_time_model",
            "sample_rate": playback_rate,
            "total_underrun_seconds": sum(item["duration_seconds"] for item in underrun_intervals),
            "underrun_count": len(underrun_intervals),
            "underrun_intervals": underrun_intervals,
        },
        "blocks": blocks,
    }


def summarize_runs(runs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    successful = [run for run in runs if run.get("status") == "ok"]
    stop_reasons = Counter(str(run.get("stop_reason")) for run in runs)
    return {
        "run_count": len(runs),
        "success_count": len(successful),
        "error_count": len(runs) - len(successful),
        "generate_seconds": timing_summary(run.get("generate_seconds") for run in successful),
        "rtf": timing_summary(run.get("rtf") for run in successful),
        "first_block_seconds": timing_summary(
            run.get("first_block_seconds") for run in successful
        ),
        "first_audible_playback_seconds": timing_summary(
            (run.get("first_audible") or {}).get("playback_seconds")
            for run in successful
        ),
        "first_block_samples": timing_summary(
            run.get("first_block_samples") for run in successful
        ),
        "callback_interval_seconds": timing_summary(
            (run.get("callback_intervals") or {}).get("p50")
            for run in successful
            if (run.get("callback_intervals") or {}).get("p50") is not None
        ),
        "audio_seconds": timing_summary(run.get("audio_seconds") for run in successful),
        "audio_samples": timing_summary(run.get("audio_samples") for run in successful),
        "output_codec_frames": timing_summary(
            run.get("reported_codec_frames")
            if run.get("reported_codec_frames") is not None
            else run.get("inferred_codec_frames_exact")
            for run in successful
        ),
        "playback_underrun_seconds": timing_summary(
            (run.get("playback") or {}).get("total_underrun_seconds")
            for run in successful
        ),
        "runs_with_playback_underrun": sum(
            1
            for run in successful
            if ((run.get("playback") or {}).get("underrun_count") or 0) > 0
        ),
        "stop_reason_counts": dict(sorted(stop_reasons.items())),
    }


def sample_frame_matches(run: Mapping[str, Any]) -> bool:
    return bool(
        run.get("sample_frame_match") is True
        or (
            run.get("sample_frame_match") is None
            and run.get("sample_count_matches_frames") is True
        )
    )


def realtime_gate(runs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    summary = summarize_runs(runs)
    rtf_p95 = (summary.get("rtf") or {}).get("p95")
    underruns = summary["runs_with_playback_underrun"]
    errors = summary["error_count"]
    incomplete = sum(run.get("stop_reason") != "eos" for run in runs)
    inaudible = sum(not run.get("first_audible") for run in runs)
    invalid_frames = sum(not sample_frame_matches(run) for run in runs)
    passed = (
        rtf_p95 is not None
        and rtf_p95 <= 0.85
        and underruns == 0
        and errors == 0
        and incomplete == 0
        and inaudible == 0
        and invalid_frames == 0
    )
    return {
        "rtf_p95_max": 0.85,
        "require_zero_playback_underrun": True,
        "rtf_p95": rtf_p95,
        "runs_with_playback_underrun": underruns,
        "error_count": errors,
        "non_eos_count": incomplete,
        "inaudible_count": inaudible,
        "sample_frame_mismatch_count": invalid_frames,
        "passed": passed,
    }


def concurrent_realtime_gate(runs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    summary = summarize_runs(runs)
    rtf_p95 = (summary.get("rtf") or {}).get("p95")
    underruns = summary["runs_with_playback_underrun"]
    errors = summary["error_count"]
    incomplete = sum(run.get("stop_reason") != "eos" for run in runs)
    inaudible = sum(not run.get("first_audible") for run in runs)
    invalid_frames = sum(not sample_frame_matches(run) for run in runs)
    coverage_failures = sum(
        (run.get("asr") or {}).get("coverage_passed") is not True
        or float((run.get("asr") or {}).get("coverage_ratio") or 0.0)
        < ASR_COVERAGE_MIN_RATIO
        for run in runs
    )
    protocol_failures = sum(
        not math.isclose(
            float((run.get("asr") or {}).get("schedule_interval_seconds") or -1.0),
            ASR_INTERVAL_SECONDS,
            abs_tol=1e-12,
        )
        or int((run.get("asr") or {}).get("queue_drop_count", -1)) != 0
        for run in runs
    )
    asr_mismatch = sum(
        (run.get("asr") or {}).get("session_status") != "ok"
        or ((run.get("asr") or {}).get("session_summary") or {}).get("all_compared_transcripts_match") is not True
        for run in runs
    )
    passed = (
        rtf_p95 is not None
        and rtf_p95 <= 1.00
        and underruns == 0
        and errors == 0
        and coverage_failures == 0
        and protocol_failures == 0
        and asr_mismatch == 0
        and incomplete == 0
        and inaudible == 0
        and invalid_frames == 0
    )
    return {
        "rtf_p95_max": 1.00,
        "require_zero_playback_underrun": True,
        "asr_coverage_min_ratio": ASR_COVERAGE_MIN_RATIO,
        "coverage_basis": "union of successful correct ASR inference intervals intersected with TTS wall time",
        "require_fixed_asr_interval_seconds": ASR_INTERVAL_SECONDS,
        "require_zero_asr_queue_drops": True,
        "rtf_p95": rtf_p95,
        "runs_with_playback_underrun": underruns,
        "asr_coverage_failure_count": coverage_failures,
        "asr_protocol_failure_count": protocol_failures,
        "asr_session_or_transcript_errors": asr_mismatch,
        "error_count": errors,
        "non_eos_count": incomplete,
        "inaudible_count": inaudible,
        "sample_frame_mismatch_count": invalid_frames,
        "passed": passed,
    }


class AsrWorkerClient:
    """Control one isolated, preloaded ASR worker through its JSON event pipe."""

    def __init__(self, args: argparse.Namespace, device: str, work_dir: Path) -> None:
        self.args = args
        self.device = device.upper()
        self.work_dir = work_dir
        self.cache_dir = work_dir / "cache"
        self.report_path = work_dir / f"asr_{self.device.lower()}.json"
        self.log_path = work_dir / f"asr_{self.device.lower()}.log"
        self.process: subprocess.Popen[str] | None = None
        self.events: queue.Queue[dict[str, Any] | BaseException | None] = queue.Queue()
        self.stdout_lines: list[str] = []
        self.load_event: dict[str, Any] | None = None
        self.sessions: list[dict[str, Any]] = []
        self.final_report: dict[str, Any] | None = None

    @property
    def command(self) -> list[str]:
        return [
            self.args.asr_python,
            "-I",
            "-B",
            "-X",
            "utf8",
            str(ASR_WORKER),
            "--device",
            self.device,
            "--model-dir",
            str(Path(self.args.asr_model_dir).expanduser().resolve()),
            "--sample",
            str(Path(self.args.asr_sample).expanduser().resolve()),
            "--cache-dir",
            str(self.cache_dir),
            "--out",
            str(self.report_path),
            "--warmups",
            str(self.args.asr_warmups),
            "--language",
            "Chinese",
            "--expected-text",
            DEFAULT_ASR_EXPECTED,
            "--interval",
            str(ASR_INTERVAL_SECONDS),
            "--serve",
        ]

    def _reader(self) -> None:
        assert self.process is not None and self.process.stdout is not None
        try:
            for line in self.process.stdout:
                self.stdout_lines.append(line.rstrip("\r\n"))
                if line.startswith(ASR_EVENT_PREFIX):
                    try:
                        payload = json.loads(line[len(ASR_EVENT_PREFIX) :])
                        if isinstance(payload, dict):
                            self.events.put(payload)
                        else:
                            raise ValueError("ASR event is not an object")
                    except Exception as exc:  # noqa: BLE001
                        self.events.put(exc)
        except BaseException as exc:  # noqa: BLE001
            self.events.put(exc)
        finally:
            self.events.put(None)

    def start(self, timeout_seconds: float = 900.0) -> dict[str, Any]:
        self.work_dir.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONHOME", None)
        env["PYTHONNOUSERSITE"] = "1"
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self.process = subprocess.Popen(
            self.command,
            cwd=ROOT,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=creationflags,
        )
        threading.Thread(
            target=self._reader,
            name=f"asr-{self.device}-reader",
            daemon=True,
        ).start()
        self.load_event = self._wait_event("ready", timeout_seconds=timeout_seconds)
        return self.load_event

    def _wait_event(
        self,
        event_name: str,
        *,
        timeout_seconds: float,
        label: str | None = None,
    ) -> dict[str, Any]:
        deadline = time.monotonic() + timeout_seconds
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                tail = "\n".join(self.stdout_lines[-20:])
                raise TimeoutError(
                    f"ASR {self.device} timed out waiting for {event_name}; log tail:\n{tail}"
                )
            try:
                event = self.events.get(timeout=min(remaining, 0.5))
            except queue.Empty:
                if self.process is not None and self.process.poll() is not None:
                    tail = "\n".join(self.stdout_lines[-20:])
                    raise RuntimeError(
                        f"ASR {self.device} exited rc={self.process.returncode} while waiting "
                        f"for {event_name}; log tail:\n{tail}"
                    )
                continue
            if event is None:
                if self.process is not None and self.process.poll() is not None:
                    tail = "\n".join(self.stdout_lines[-20:])
                    raise RuntimeError(
                        f"ASR {self.device} event stream closed while waiting for "
                        f"{event_name}; log tail:\n{tail}"
                    )
                continue
            if isinstance(event, BaseException):
                raise RuntimeError(f"ASR event reader failed: {event}") from event
            kind = event.get("event")
            if kind == "command_error":
                raise RuntimeError(f"ASR command error: {event}")
            if kind == event_name and (
                label is None or event.get("label") == label
            ):
                return event

    def _send(self, line: str) -> None:
        if self.process is None or self.process.stdin is None:
            raise RuntimeError(f"ASR {self.device} worker is not started")
        if self.process.poll() is not None:
            tail = "\n".join(self.stdout_lines[-20:])
            raise RuntimeError(
                f"ASR {self.device} worker exited rc={self.process.returncode}; "
                f"log tail:\n{tail}"
            )
        self.process.stdin.write(line + "\n")
        self.process.stdin.flush()

    def begin(self, label: str, timeout_seconds: float = 30.0) -> None:
        payload = json.dumps(
            {"label": label, "interval_seconds": ASR_INTERVAL_SECONDS, "max_calls": 0},
            ensure_ascii=False,
        )
        self._send("GO " + payload)
        self._wait_event(
            "session_start", timeout_seconds=timeout_seconds, label=label
        )

    def stop(self, label: str, timeout_seconds: float = 120.0) -> dict[str, Any]:
        self._send("STOP")
        event = self._wait_event(
            "session_end", timeout_seconds=timeout_seconds, label=label
        )
        session = event.get("session")
        if not isinstance(session, dict):
            raise RuntimeError(f"ASR session_end lacked an object: {event}")
        self.sessions.append(session)
        return session

    def close(self, timeout_seconds: float = 60.0) -> dict[str, Any] | None:
        if self.process is None:
            return self.final_report
        if self.process.poll() is None:
            try:
                self._send("SHUTDOWN")
                self.process.wait(timeout=timeout_seconds)
            except Exception:  # noqa: BLE001
                self.process.kill()
                self.process.wait(timeout=10.0)
        if self.report_path.exists():
            parsed = json.loads(self.report_path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                self.final_report = parsed
        return self.final_report


def overlap_seconds(
    first_start_ns: int | None,
    first_end_ns: int | None,
    second_start_ns: int | None,
    second_end_ns: int | None,
) -> float:
    values = (first_start_ns, first_end_ns, second_start_ns, second_end_ns)
    if any(value is None for value in values):
        return 0.0
    overlap_ns = max(0, min(int(first_end_ns), int(second_end_ns)) - max(
        int(first_start_ns), int(second_start_ns)
    ))
    return overlap_ns / 1e9


def merge_epoch_intervals(
    intervals: Iterable[tuple[int, int]],
) -> list[tuple[int, int]]:
    ordered = sorted((int(start), int(end)) for start, end in intervals if end > start)
    if not ordered:
        return []
    merged: list[list[int]] = [[ordered[0][0], ordered[0][1]]]
    for start, end in ordered[1:]:
        if start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(start, end) for start, end in merged]


def annotate_asr_overlap(
    session: Mapping[str, Any],
    *,
    tts_start_epoch_ns: int | None,
    tts_end_epoch_ns: int | None,
) -> dict[str, Any]:
    calls = []
    coverage_intervals: list[tuple[int, int]] = []
    tts_wall_ns = (
        max(0, int(tts_end_epoch_ns) - int(tts_start_epoch_ns))
        if tts_start_epoch_ns is not None and tts_end_epoch_ns is not None
        else 0
    )
    for raw_call in session.get("calls") or []:
        call = dict(raw_call)
        start_ns = call.get("start_epoch_ns")
        end_ns = call.get("end_epoch_ns")
        eligible = bool(
            call.get("status") == "ok"
            and call.get("expected_match") is True
            and start_ns is not None
            and end_ns is not None
            and int(end_ns) > int(start_ns)
        )
        intersection: tuple[int, int] | None = None
        if eligible and tts_start_epoch_ns is not None and tts_end_epoch_ns is not None:
            overlap_start = max(int(start_ns), int(tts_start_epoch_ns))
            overlap_end = min(int(end_ns), int(tts_end_epoch_ns))
            if overlap_end > overlap_start:
                intersection = (overlap_start, overlap_end)
                coverage_intervals.append(intersection)
        value = 0.0 if intersection is None else (intersection[1] - intersection[0]) / 1e9
        call["coverage_eligible"] = eligible
        call["tts_overlap_seconds"] = value
        call["overlaps_tts"] = value > 0.0
        call["tts_intersection"] = (
            None
            if intersection is None
            else {
                "start_epoch_ns": intersection[0],
                "end_epoch_ns": intersection[1],
                "seconds": value,
            }
        )
        calls.append(call)
    overlapped = [call for call in calls if call["overlaps_tts"]]
    merged = merge_epoch_intervals(coverage_intervals)
    covered_ns = sum(end - start for start, end in merged)
    coverage_ratio = (
        min(1.0, covered_ns / tts_wall_ns) if tts_wall_ns > 0 else 0.0
    )
    coverage_passed = bool(
        tts_wall_ns > 0 and coverage_ratio >= ASR_COVERAGE_MIN_RATIO
    )
    return {
        "label": session.get("label"),
        "status": session.get("status"),
        "wall_seconds": session.get("wall_seconds"),
        "schedule_interval_seconds": session.get("interval_seconds"),
        "schedule_policy": session.get("schedule_policy"),
        "queue_drop_count": session.get("queue_drop_count"),
        "started_epoch_ns": session.get("started_epoch_ns"),
        "ended_epoch_ns": session.get("ended_epoch_ns"),
        "summary": session.get("summary"),
        "tts_interval_epoch_ns": {
            "start": tts_start_epoch_ns,
            "end": tts_end_epoch_ns,
        },
        "tts_wall_seconds": tts_wall_ns / 1e9 if tts_wall_ns else 0.0,
        "coverage_seconds": covered_ns / 1e9,
        "covered_ratio": coverage_ratio,
        "coverage_ratio": coverage_ratio,
        "coverage_min_ratio": ASR_COVERAGE_MIN_RATIO,
        "coverage_passed": coverage_passed,
        "coverage_intervals_epoch_ns": [
            {
                "start_epoch_ns": start,
                "end_epoch_ns": end,
                "seconds": (end - start) / 1e9,
            }
            for start, end in merged
        ],
        "overlap_call_count": len(overlapped),
        "overlap_correct_call_count": sum(
            call.get("status") == "ok" and call.get("expected_match") is True
            for call in overlapped
        ),
        "overlap_seconds_total": sum(
            call["tts_overlap_seconds"] for call in overlapped
        ),
        "calls": calls,
    }


def summarize_asr_sessions(sessions: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    calls = [
        call
        for session in sessions
        for call in (session.get("calls") or [])
    ]
    successful = [call for call in calls if call.get("status") == "ok"]
    compared = [
        bool(call.get("expected_match"))
        for call in calls
        if call.get("expected_match") is not None
    ]
    return {
        "session_count": len(sessions),
        "call_count": len(calls),
        "success_count": len(successful),
        "error_count": len(calls) - len(successful),
        "overlap_call_count": sum(
            1 for call in calls if call.get("tts_overlap_seconds", 0.0) > 0.0
        ),
        "coverage_ratios": [
            session.get("coverage_ratio") for session in sessions
        ],
        "coverage_pass_count": sum(
            session.get("coverage_passed") is True for session in sessions
        ),
        "coverage_failure_count": sum(
            session.get("coverage_passed") is not True for session in sessions
        ),
        "minimum_coverage_ratio": min(
            (
                float(session["coverage_ratio"])
                for session in sessions
                if session.get("coverage_ratio") is not None
            ),
            default=None,
        ),
        "seconds": timing_summary(call.get("seconds") for call in successful),
        "scheduled_lateness_seconds": timing_summary(
            call.get("scheduled_lateness_seconds") for call in calls
        ),
        "transcript_match_count": sum(compared),
        "transcript_compared_count": len(compared),
        "all_compared_transcripts_match": all(compared) if compared else None,
    }


def asr_stock_evidence_gate(conditions: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    failures: list[dict[str, Any]] = []
    checked_binary_count = 0
    if not conditions:
        failures.append({
            "device": None,
            "reasons": ["no ASR conditions were measured"],
        })
    for condition in conditions:
        runtime = condition.get("runtime") or {}
        stock = runtime.get("stock_genai") or {}
        assets = runtime.get("runtime_assets") or {}
        actual_device = runtime.get("actual_device") or {}
        loaded_binaries = assets.get("loaded_binaries") or {}
        loaded_entries = list(loaded_binaries.get("binaries") or [])
        checked_binary_count += len(loaded_entries)
        reasons: list[str] = []
        if stock.get("passed") is not True:
            reasons.append("module path restriction failed or missing")
        required_manifests = [
            assets.get("interpreter"), assets.get("module"),
            assets.get("model"), (assets.get("input") or {}).get("asset"),
        ]
        complete_manifests = all(
            isinstance(item, Mapping)
            and item.get("complete") is True
            and int(item.get("file_count") or 0) > 0
            and len(item.get("files") or []) == int(item.get("file_count") or 0)
            and all(
                isinstance(entry, Mapping)
                and isinstance(entry.get("sha256"), str)
                and len(entry["sha256"]) == 64
                and isinstance(entry.get("bytes"), int)
                and entry["bytes"] >= 0
                and not entry.get("error")
                for entry in item.get("files") or []
            )
            for item in required_manifests
        )
        if assets.get("hashes_complete") is not True or not complete_manifests:
            reasons.append("interpreter/module/model/input hashes incomplete")
        if loaded_binaries.get("checked_after_pipeline_load") is not True:
            reasons.append("post-load binary evidence missing")
        if loaded_binaries.get("complete") is not True:
            reasons.append("post-load OpenVINO binary hashes incomplete")
        if not loaded_entries:
            reasons.append("post-load OpenVINO binary evidence is empty")
        elif any(
            not isinstance(entry, Mapping)
            or not isinstance(entry.get("sha256"), str)
            or len(entry["sha256"]) != 64
            or not isinstance(entry.get("bytes"), int)
            or entry["bytes"] < 0
            or entry.get("error")
            for entry in loaded_entries
        ):
            reasons.append("post-load OpenVINO binary evidence is malformed")
        for entry in loaded_entries:
            raw_path = entry.get("path") if isinstance(entry, Mapping) else None
            if not isinstance(raw_path, str) or not raw_path.strip():
                reasons.append("post-load OpenVINO binary has no path")
                continue
            binary = Path(raw_path).expanduser()
            parts = [part.casefold() for part in binary.parts]
            runtime_path = (
                binary.suffix.casefold() in {".dll", ".pyd", ".so", ".dylib"}
                and (
                    any(part in {"openvino", "openvino_genai", "openvino_tokenizers"}
                        for part in parts)
                    or binary.name.casefold().startswith("openvino")
                )
            )
            if not runtime_path:
                reasons.append(f"loaded binary is not an OpenVINO runtime module: {binary}")
                continue
            try:
                resolved = binary.resolve(strict=True)
                if not resolved.is_file():
                    raise OSError("not a regular file")
                actual_bytes = resolved.stat().st_size
                digest = hashlib.sha256()
                with resolved.open("rb") as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(block)
                if actual_bytes != entry.get("bytes"):
                    reasons.append(f"loaded binary byte count mismatch: {resolved}")
                if digest.hexdigest() != entry.get("sha256"):
                    reasons.append(f"loaded binary SHA-256 mismatch: {resolved}")
            except OSError as exc:
                reasons.append(f"loaded binary cannot be verified: {binary}: {exc}")
        if actual_device.get("requested") != condition.get("device"):
            reasons.append("ASR requested-device evidence missing or mismatched")
        if actual_device.get("execution_confirmed") is not True:
            reasons.append("ASR execution placement was not observed")
        actual_devices = _device_roots(actual_device.get("execution_devices"))
        requested_devices = _device_roots(actual_device.get("requested"))
        if not actual_devices:
            reasons.append("ASR actual EXECUTION_DEVICES missing")
        elif actual_devices != requested_devices:
            reasons.append(
                "ASR actual execution device mismatch: "
                f"requested={sorted(requested_devices)} actual={sorted(actual_devices)}")
        try:
            prefix = Path(str(runtime.get("sys_prefix"))).expanduser().resolve()
            stock_package = Path(str(stock.get("expected_package"))).expanduser().resolve()
            for entry in loaded_entries:
                raw_path = entry.get("path")
                if not raw_path:
                    continue
                binary = Path(str(raw_path)).expanduser().resolve()
                name = binary.name.lower()
                if "genai-build" in str(binary).lower():
                    reasons.append(f"loaded binary uses genai-build path: {binary}")
                if prefix != binary and prefix not in binary.parents:
                    reasons.append(f"loaded OpenVINO binary is outside sys.prefix: {binary}")
                if "openvino_genai" in name and stock_package not in binary.parents:
                    reasons.append(
                        f"loaded GenAI binary is outside stock package: {binary}"
                    )
        except (OSError, RuntimeError, ValueError) as exc:
            reasons.append(f"loaded binary path validation failed: {error_text(exc)}")
        if reasons:
            failures.append(
                {
                    "device": condition.get("device"),
                    "reasons": reasons,
                    "stock_genai": jsonable(stock),
                    "loaded_binary_hash_count": len(
                        loaded_binaries.get("binaries") or []
                    ),
                }
            )
    return {
        "passed": not failures,
        "checked_condition_count": len(conditions),
        "checked_loaded_binary_count": checked_binary_count,
        "failed_condition_count": len(failures),
        "failures": failures,
        "device_evidence_claim": (
            "ASR passes only when per-inference EXECUTION_DEVICES are observed "
            "and match the requested device."
        ),
    }


def build_selection_gate(
    report: Mapping[str, Any],
    spec: Mapping[str, Any],
) -> dict[str, Any]:
    conditions = list((report.get("asr") or {}).get("conditions") or [])
    all_runs = [
        *list(report.get("warmups") or []),
        *list(report.get("baseline_timed") or []),
        *[
            run
            for condition in conditions
            for run in (condition.get("tts_timed") or [])
        ],
    ]
    baseline_gate = realtime_gate(list(report.get("baseline_timed") or []))
    concurrent_gates = [
        {
            "device": condition.get("device"),
            "measurement_status": condition.get("status"),
            "gate": concurrent_realtime_gate(condition.get("tts_timed") or []),
        }
        for condition in conditions
    ]
    predictor_device_gate = tts_component_device_gate(all_runs)
    decoder_device_gate = decoder_execution_device_gate(
        report.get("actual_devices"), spec
    )
    tts_device_passed = bool(
        predictor_device_gate.get("passed") is True
        and decoder_device_gate.get("passed") is True
    )
    stock_gate = asr_stock_evidence_gate(conditions)
    measurement_completed = report.get("status") == "ok"
    baseline_passed = baseline_gate.get("passed") is True
    measured_devices = {str(item.get("device", "")).upper() for item in conditions}
    required_devices = {"GPU", "NPU"}
    concurrent_passed = bool(
        required_devices.issubset(measured_devices)
        and all(item["gate"].get("passed") is True for item in concurrent_gates)
    )
    asr_stock_passed = bool(required_devices.issubset(measured_devices) and stock_gate.get("passed") is True)
    measured_runs = [
        *list(report.get("baseline_timed") or []),
        *[run for condition in conditions for run in (condition.get("tts_timed") or [])],
    ]
    actual_playback_passed = bool(measured_runs) and all(
        (run.get("playback") or {}).get("backend") == "windows_waveout"
        and (run.get("playback") or {}).get("continuity_proven") is True
        and (run.get("first_audible") or {}).get("playback_seconds") is not None
        for run in measured_runs
    )
    def per_round_counts(runs: Sequence[Mapping[str, Any]]) -> dict[int, int]:
        counts: dict[int, int] = {}
        for run in runs:
            if isinstance(run.get("round"), int):
                key = int(run["round"])
                counts[key] = counts.get(key, 0) + 1
        return counts
    baseline_counts = per_round_counts(list(report.get("baseline_timed") or []))
    warmup_counts = per_round_counts(list(report.get("warmups") or []))
    baseline_rounds = {r for r, n in baseline_counts.items() if n >= 10 and warmup_counts.get(r, 0) >= 3}
    asr_rounds = {
        str(condition.get("device", "")).upper(): {
            r for r, n in per_round_counts(condition.get("tts_timed") or []).items() if n >= 10
        }
        for condition in conditions
    }
    protocol_passed = len(baseline_rounds) >= 2 and all(
        len(asr_rounds.get(device, set())) >= 2 for device in required_devices
    )
    performance_passed = bool(
        measurement_completed
        and baseline_passed
        and concurrent_passed
        and tts_device_passed
        and asr_stock_passed
        and actual_playback_passed
        and protocol_passed
    )
    quality_passed = (report.get("quality_gate") or {}).get("passed") is True
    review_passed = (report.get("independent_review_gate") or {}).get("passed") is True
    passed = bool(performance_passed and quality_passed and review_passed)
    return {
        "passed": passed,
        "performance_passed": performance_passed,
        "actual_playback_passed": actual_playback_passed,
        "paired_sample_protocol_passed": protocol_passed,
        "candidate_interleaving_requires_independent_verification": True,
        "required_asr_devices": sorted(required_devices),
        "measured_asr_devices": sorted(measured_devices),
        "frozen_quality_passed": quality_passed,
        "independent_review_passed": review_passed,
        "status_semantics": (
            "status=ok means measurement completed; selection_eligible captures all protocol gates"
        ),
        "measurement_completed": measurement_completed,
        "baseline_realtime_gate": baseline_gate,
        "baseline_gate_passed": baseline_passed,
        "concurrent_asr_gates": concurrent_gates,
        "concurrent_asr_gates_passed": concurrent_passed,
        "tts_component_device_gate": {
            "passed": tts_device_passed,
            "talker_and_code_predictor": predictor_device_gate,
            "decoder": decoder_device_gate,
        },
        "asr_stock_evidence_gate": stock_gate,
        "candidate_requested_devices": jsonable(spec.get("devices") or {}),
        "candidate_primary_device": spec.get("device"),
    }


def worker_spec_from_args(args: argparse.Namespace) -> dict[str, Any]:
    if args.candidate_spec_json:
        raw = json.loads(args.candidate_spec_json)
    else:
        if not args.candidates_file:
            raise ValueError("--candidates-file is required without --candidate-spec-json")
        payload = json.loads(Path(args.candidates_file).read_text(encoding="utf-8"))
        if args.candidate not in payload:
            raise ValueError(
                f"unknown candidate {args.candidate}; available: {sorted(payload)}"
            )
        raw = payload[args.candidate]
    return normalize_spec(args.candidate, raw)


def run_tts_worker(args: argparse.Namespace) -> int:
    process_started_perf_ns = time.perf_counter_ns()
    report_path = Path(args.report).expanduser().resolve()
    cache_dir = Path(args.cache_dir).expanduser().resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "schema_version": 1,
        "kind": "streaming_tts_candidate",
        "status": "initializing",
        "selection_eligible": None,
        "selection_gate": None,
        "candidate": args.candidate,
        "chunk_frames": args.chunk_frames,
        "pid": os.getpid(),
        "python_executable": sys.executable,
        "isolated_mode": bool(sys.flags.isolated),
        "cwd": str(Path.cwd()),
        "started_utc": utc_now(),
        "finished_utc": None,
        "report_path": str(report_path),
        "cache_dir": str(cache_dir),
        "benchmark_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "streaming_tts_sha256": hashlib.sha256((ROOT / "streaming_tts.py").read_bytes()).hexdigest(),
        "cache_files_before": cache_file_count(cache_dir),
        "text": args.text,
        "language": args.language,
        "seed": args.seed,
        "max_new_tokens": args.max_new_tokens,
        "protocol": {
            "rounds": args.rounds,
            "warmup_per_round": args.warmup,
            "timed_per_round": args.timed,
            "playback_rate": args.playback_rate,
            "audible_dbfs": args.audible_dbfs,
            "samples_per_codec_frame": SAMPLES_PER_CODEC_FRAME,
            "virtual_playback_starts_at_first_block": True,
            "playback_backend": "windows_waveout" if args.playback_device is not None else "virtual_time_model",
            "playback_device": args.playback_device,
            "asr_devices": args.asr_devices,
            "asr_tts_runs_per_device": args.asr_tts_runs if args.asr_devices else 0,
            "asr_interval_seconds": args.asr_interval if args.asr_devices else None,
            "asr_schedule_policy": "fixed_deadline_no_drop",
            "asr_coverage_min_ratio": ASR_COVERAGE_MIN_RATIO,
            "asr_coverage_basis": (
                "successful correct ASR inference interval union intersected with each TTS request wall time"
            ),
            "status_semantics": "status=ok means measurement completed; selection_eligible is separate",
        },
        "setup": None,
        "cold_load": {
            "setup_and_import_seconds": None,
            "construct_seconds": None,
            "process_to_ready_seconds": None,
            "cache_files_before": cache_file_count(cache_dir),
            "cache_files_after_construct": None,
            "constructor": None,
        },
        "actual_devices": None,
        "warmups": [],
        "baseline_timed": [],
        "asr": {
            "enabled": bool(args.asr_devices),
            "conditions": [],
            "processes": [],
        },
        "summary": {},
        "error": None,
        "traceback": None,
    }
    atomic_write_json(report_path, report)
    tts: Any = None
    asr_clients: dict[str, AsrWorkerClient] = {}
    exit_code = 1
    try:
        perf_path = report_path.with_suffix(".component-perf.json")
        os.environ["OV_GENAI_QWEN_TTS_PERF"] = "1"
        os.environ["OV_GENAI_QWEN_TTS_PERF_JSON"] = str(perf_path)
        report["component_perf_path"] = str(perf_path)
        spec = worker_spec_from_args(args)
        if args.genai_build and args.genai_build.lower() not in {"none", "false", "0"}:
            spec["genai_build_dir"] = args.genai_build
            spec["local_genai"] = False
        report["candidate_spec"] = spec
        print(f"[{args.candidate} k={args.chunk_frames}] importing StreamingTTS", flush=True)
        streaming_class, setup = import_streaming_tts(spec)
        report["setup"] = setup
        report["cold_load"]["setup_and_import_seconds"] = (
            (setup.get("setup_seconds") or 0.0)
            + (setup.get("candidate_genai_import_seconds") or 0.0)
            + (setup.get("import_seconds") or 0.0)
        )
        construct_started = time.perf_counter()
        tts, constructor = construct_streaming_tts(
            streaming_class,
            spec,
            chunk_frames=args.chunk_frames,
            cache_dir=cache_dir,
        )
        report["cold_load"]["construct_seconds"] = time.perf_counter() - construct_started
        report["cold_load"]["process_to_ready_seconds"] = (
            time.perf_counter_ns() - process_started_perf_ns
        ) / 1e9
        report["cold_load"]["cache_files_after_construct"] = cache_file_count(cache_dir)
        report["cold_load"]["constructor"] = constructor
        report["actual_devices"] = actual_device_record(tts, spec)
        report["status"] = "warming"
        atomic_write_json(report_path, report)
        print(
            f"[{args.candidate} k={args.chunk_frames}] ready in "
            f"{report['cold_load']['process_to_ready_seconds']:.3f}s",
            flush=True,
        )

        def measure(label: str, round_index: int, sequence_index: int) -> dict[str, Any]:
            perf_path.unlink(missing_ok=True)
            run = run_streaming_request(
                tts,
                text=args.text,
                language=args.language,
                seed=args.seed,
                max_new_tokens=args.max_new_tokens,
                playback_rate=args.playback_rate,
                audible_dbfs=args.audible_dbfs,
                playback_device=args.playback_device,
            )
            if perf_path.is_file():
                try:
                    run["component_perf"] = json.loads(perf_path.read_text(encoding="utf-8"))
                except (OSError, ValueError) as exc:
                    run["component_perf_error"] = error_text(exc)
            run["component_device_evidence"] = component_device_evidence(
                run.get("component_perf"),
                spec,
                component_perf_error=run.get("component_perf_error"),
            )
            run.update(
                {
                    "label": label,
                    "round": round_index,
                    "sequence_index": sequence_index,
                }
            )
            return run

        for round_index in range(args.rounds):
            for index in range(args.warmup):
                label = f"warmup_r{round_index:02d}_{index:02d}"
                run = measure(label, round_index, index)
                report["warmups"].append(run)
                atomic_write_json(report_path, report)
                print(
                    f"[{args.candidate} k={args.chunk_frames}] {label}: "
                    f"{run['status']} {run['generate_seconds']:.3f}s",
                    flush=True,
                )
            for index in range(args.timed):
                label = f"baseline_r{round_index:02d}_{index:02d}"
                run = measure(label, round_index, index)
                report["baseline_timed"].append(run)
                atomic_write_json(report_path, report)
                print(
                    f"[{args.candidate} k={args.chunk_frames}] {label}: "
                    f"{run['status']} first={run['first_block_seconds']} "
                    f"RTF={run['rtf']}",
                    flush=True,
                )

        if args.asr_devices:
            report["status"] = "asr"
            for raw_device in parse_csv(args.asr_devices):
                device = raw_device.upper()
                condition: dict[str, Any] = {
                    "device": device,
                    "status": "initializing",
                    "worker_command": None,
                    "worker_report_path": None,
                    "load_event": None,
                    "cold_load_seconds": None,
                    "warmups": None,
                    "sessions": [],
                    "summary": None,
                    "error": None,
                }
                report["asr"]["conditions"].append(condition)
                client = AsrWorkerClient(
                    args,
                    device,
                    cache_dir.parent / "asr" / device.lower(),
                )
                client_work_dir = cache_dir.parent / "asr" / device.lower()
                asr_clients[device] = client
                condition["worker_command"] = client.command
                condition["worker_report_path"] = str(client.report_path)
                atomic_write_json(report_path, report)
                try:
                    load_event = client.start(timeout_seconds=args.asr_load_timeout)
                    condition["load_event"] = load_event
                    condition["status"] = "ready"
                    atomic_write_json(report_path, report)
                    for round_index in range(args.rounds):
                        for index in range(args.asr_tts_runs):
                            label = (
                                f"asr_{device.lower()}_r{round_index:02d}_{index:02d}"
                            )
                            client.begin(label)
                            run = measure(label, round_index, index)
                            run["asr_condition"] = device
                            try:
                                session = client.stop(
                                    label, timeout_seconds=args.asr_session_timeout
                                )
                                annotated = annotate_asr_overlap(
                                    session,
                                    tts_start_epoch_ns=run.get("run_started_epoch_ns"),
                                    tts_end_epoch_ns=run.get("run_finished_epoch_ns"),
                                )
                                condition["sessions"].append(annotated)
                                run["asr"] = {
                                    "device": device,
                                    "label": label,
                                    "session_status": annotated["status"],
                                    "session_summary": annotated["summary"],
                                    "schedule_interval_seconds": annotated[
                                        "schedule_interval_seconds"
                                    ],
                                    "schedule_policy": annotated["schedule_policy"],
                                    "queue_drop_count": annotated["queue_drop_count"],
                                    "tts_interval_epoch_ns": annotated[
                                        "tts_interval_epoch_ns"
                                    ],
                                    "tts_wall_seconds": annotated["tts_wall_seconds"],
                                    "coverage_seconds": annotated["coverage_seconds"],
                                    "coverage_ratio": annotated["coverage_ratio"],
                                    "coverage_min_ratio": annotated[
                                        "coverage_min_ratio"
                                    ],
                                    "coverage_passed": annotated["coverage_passed"],
                                    "coverage_intervals_epoch_ns": annotated[
                                        "coverage_intervals_epoch_ns"
                                    ],
                                    "overlap_call_count": annotated["overlap_call_count"],
                                    "overlap_correct_call_count": annotated["overlap_correct_call_count"],
                                    "overlap_seconds_total": annotated[
                                        "overlap_seconds_total"
                                    ],
                                }
                            except Exception as exc:  # noqa: BLE001
                                run["asr"] = {
                                    "device": device,
                                    "label": label,
                                    "error": error_text(exc),
                                }
                            report["asr"]["conditions"][-1]["tts_timed"] = (
                                report["asr"]["conditions"][-1].get("tts_timed", [])
                                + [run]
                            )
                            atomic_write_json(report_path, report)
                            print(
                                f"[{args.candidate} k={args.chunk_frames}] {label}: "
                                f"TTS={run['status']} ASR="
                                f"{(run.get('asr') or {}).get('session_status')}",
                                flush=True,
                            )
                    condition["summary"] = summarize_asr_sessions(
                        condition["sessions"]
                    )
                    condition["status"] = (
                        "error"
                        if condition["summary"]["error_count"]
                        or any(
                            (run.get("asr") or {}).get("error")
                            for run in condition.get("tts_timed", [])
                        )
                        else "ok"
                    )
                except Exception as exc:  # noqa: BLE001
                    condition["status"] = "error"
                    condition["error"] = error_text(exc)
                    condition["traceback"] = traceback.format_exc()
                finally:
                    try:
                        final_report = client.close()
                    except Exception as exc:  # noqa: BLE001
                        final_report = None
                        condition["close_error"] = error_text(exc)
                    if final_report:
                        condition["cold_load_seconds"] = final_report.get("load_seconds")
                        condition["warmups"] = final_report.get("warmups")
                        condition["runtime"] = final_report.get("runtime")
                    report["asr"]["processes"].append(
                        {
                            "device": device,
                            "work_dir": str(client_work_dir),
                            "report_path": str(client.report_path),
                            "log_tail": client.stdout_lines[-50:],
                            "final_report": final_report,
                        }
                    )
                    atomic_write_json(report_path, report)

        baseline_summary = summarize_runs(report["baseline_timed"])
        baseline_gate = realtime_gate(report["baseline_timed"])
        report["summary"] = {
            "baseline": baseline_summary,
            "baseline_realtime_gate": baseline_gate,
            "warmups": summarize_runs(report["warmups"]),
            "asr_conditions": [
                {
                    "device": condition["device"],
                    "status": condition["status"],
                    "tts_summary": summarize_runs(condition.get("tts_timed", [])),
                    "realtime_gate": concurrent_realtime_gate(
                        condition.get("tts_timed", [])
                    ),
                    "asr_summary": condition.get("summary"),
                    "cold_load_seconds": condition.get("cold_load_seconds"),
                }
                for condition in report["asr"]["conditions"]
            ],
        }
        timed_ok = baseline_summary["error_count"] == 0
        warmup_ok = (report["summary"]["warmups"]["error_count"] == 0)
        asr_ok = all(
            condition["status"] == "ok" for condition in report["asr"]["conditions"]
        )
        all_tts_ok = all(
            run.get("status") == "ok"
            for condition in report["asr"]["conditions"]
            for run in condition.get("tts_timed", [])
        )
        report["status"] = (
            "ok"
            if timed_ok and warmup_ok and asr_ok and all_tts_ok
            else "partial"
            if timed_ok and all_tts_ok
            else "error"
        )
        report["selection_gate"] = build_selection_gate(report, spec)
        report["selection_eligible"] = report["selection_gate"]["passed"]
        exit_code = 0 if report["status"] in {"ok", "partial"} else 1
    except Exception as exc:  # noqa: BLE001
        report["status"] = "error"
        report["error"] = error_text(exc)
        report["traceback"] = traceback.format_exc()
        print(report["traceback"], file=sys.stderr, flush=True)
    finally:
        for device, client in asr_clients.items():
            try:
                client.close()
            except Exception as exc:  # noqa: BLE001
                report["asr"].setdefault("shutdown_errors", {})[device] = error_text(exc)
        close = getattr(tts, "close", None)
        if callable(close):
            try:
                close()
            except Exception as exc:  # noqa: BLE001
                report["close_error"] = error_text(exc)
        report["cache_files_after"] = cache_file_count(cache_dir)
        report["finished_utc"] = utc_now()
        atomic_write_json(report_path, report)
        print(
            f"report -> {report_path} status={report['status']} "
            f"selection_eligible={report.get('selection_eligible')}",
            flush=True,
        )
    return exit_code


def add_common_measurement_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--text", default=DEFAULT_TEXT)
    parser.add_argument("--language", default="Chinese")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--timed", type=int, default=10)
    parser.add_argument(
        "--playback-rate",
        type=int,
        choices=(PLAYBACK_RATE,),
        default=PLAYBACK_RATE,
    )
    parser.add_argument(
        "--audible-dbfs",
        type=float,
        default=-60.0,
        help="absolute sample threshold in dBFS for first-audible timing",
    )
    parser.add_argument(
        "--playback-device", type=int, default=None,
        help="explicit Windows waveOut device index for real playback; omit only for screening",
    )
    parser.add_argument("--asr-devices", default="", help="comma-separated GPU,NPU")
    parser.add_argument(
        "--asr-interval",
        type=float,
        choices=(ASR_INTERVAL_SECONDS,),
        default=ASR_INTERVAL_SECONDS,
    )
    parser.add_argument("--asr-warmups", type=int, default=1)
    parser.add_argument("--asr-tts-runs", type=int, default=10)
    parser.add_argument("--asr-python", default=str(DEFAULT_ASR_PYTHON))
    parser.add_argument("--asr-model-dir", default=str(DEFAULT_ASR_MODEL))
    parser.add_argument("--asr-sample", default=str(DEFAULT_ASR_SAMPLE))
    parser.add_argument("--asr-load-timeout", type=float, default=900.0)
    parser.add_argument("--asr-session-timeout", type=float, default=120.0)
    parser.add_argument(
        "--genai-build",
        default=str(DEFAULT_GENAI_BUILD),
        help="candidate build containing openvino_genai; pass none for wrapper's local runtime",
    )


def build_public_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", default="")
    parser.add_argument("--chunk-frames", default="4,8")
    parser.add_argument("--candidates-file", default=str(DEFAULT_CANDIDATES_FILE))
    parser.add_argument(
        "--role-candidate",
        action="append",
        default=[],
        metavar="NAME:ROLE=DEVICE,...",
        help="define an in-memory compact-role candidate",
    )
    parser.add_argument(
        "--candidate-json",
        action="append",
        default=[],
        metavar="JSON_OBJECT",
        help="merge additional candidate objects by id",
    )
    parser.add_argument("--tag", default="")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--cache-root", default=str(ROOT / "runs" / "tts-stream-20261115" / "cache"))
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--stop-on-error", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--print-schema",
        nargs="?",
        const="top",
        choices=("top", "worker", "all"),
        help="print top, worker, or both JSON schemas and exit",
    )
    add_common_measurement_args(parser)
    return parser


def build_worker_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Internal streaming benchmark worker")
    parser.add_argument("--_worker", action="store_true", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--chunk-frames", type=int, required=True)
    parser.add_argument("--candidate-spec-json", default=None)
    parser.add_argument("--candidates-file", default=None)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--report", required=True)
    add_common_measurement_args(parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if "--_worker" in arguments:
        args = build_worker_parser().parse_args(arguments)
        if args.chunk_frames < 1:
            raise SystemExit("[error] chunk frames must be positive")
        if args.playback_rate != PLAYBACK_RATE:
            raise SystemExit(
                f"[error] playback rate must be fixed at {PLAYBACK_RATE} Hz"
            )
        if not -180 <= args.audible_dbfs <= 0:
            raise SystemExit("[error] audible dBFS must be in [-180, 0]")
        if args.asr_devices:
            args.asr_devices = ",".join(
                device.upper() for device in parse_csv(args.asr_devices)
            )
        return run_tts_worker(args)

    parser = build_public_parser()
    args = parser.parse_args(arguments)
    if args.print_schema:
        payload = (
            {"top": SCHEMA, "worker": WORKER_SCHEMA}
            if args.print_schema == "all"
            else SCHEMA
            if args.print_schema == "top"
            else WORKER_SCHEMA
        )
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    if not args.candidates:
        parser.error("--candidates is required (for example --candidates F,H1)")
    if not args.tag:
        parser.error("--tag is required so evidence cannot overwrite silently")
    try:
        require_safe_component("tag", args.tag)
        if args.playback_rate != PLAYBACK_RATE:
            raise ValueError(f"playback rate must be fixed at {PLAYBACK_RATE} Hz")
        if not -180 <= args.audible_dbfs <= 0:
            raise ValueError("audible dBFS must be in [-180, 0]")
        return run_orchestrator(args)
    except ValueError as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

