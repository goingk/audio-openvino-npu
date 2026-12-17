"""Batch-transcribe WAV files with the OpenVINO GenAI ASR preview stack.

The ASR model and input WAV files are read-only. Model compilation caches and
JSON reports are written to the TTS working tree by default.

``--wavs`` accepts a directory, a JSON file containing a list, or a literal
JSON list. List entries may be path strings or objects such as::

    [{"path": "clip.wav", "language": "English"}]

Example::

    python -B -X utf8 benchmark/asr_transcribe.py \
        --wavs '[{"path": "D:/project/audio/asr/benchmark/sample.wav"}]' \
        --out runs/tts-npu-20261114/validate/asr_transcribe_selftest.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

DEFAULT_MODEL_DIR = Path("D:/project/audio/asr/models/Qwen3-ASR-0.6B-ov-fp16")
DEFAULT_CACHE_DIR = Path(
    "D:/project/audio/tts/runs/tts-npu-20261114/validate/asr-transcribe-cache"
)
TARGET_SAMPLE_RATE = 16_000
MAX_NEW_TOKENS = 256


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Batch-transcribe WAV files with openvino_genai.ASRPipeline."
    )
    parser.add_argument(
        "--wavs",
        required=True,
        help="WAV directory, path to a JSON list, or a literal JSON list",
    )
    parser.add_argument("--out", required=True, help="output JSON path")
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--device", default="GPU")
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    parser.add_argument("--language", default="Chinese")
    return parser


def _json_list(source: str) -> tuple[list[Any], Path]:
    source_path = Path(source).expanduser()
    if source_path.is_file():
        try:
            payload = json.loads(source_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"cannot read JSON list {source_path}: {exc}") from exc
        base_dir = source_path.resolve().parent
    else:
        try:
            payload = json.loads(source)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"--wavs is neither a directory, an existing JSON file, nor a JSON list: {source}"
            ) from exc
        base_dir = Path.cwd()

    if not isinstance(payload, list):
        raise ValueError("--wavs JSON must be a list")
    return payload, base_dir


def load_wav_items(source: str, default_language: str) -> list[dict[str, str]]:
    source_path = Path(source).expanduser()
    if source_path.is_dir():
        wav_paths = sorted(
            (
                path
                for path in source_path.rglob("*")
                if path.is_file() and path.suffix.lower() == ".wav"
            ),
            key=lambda path: str(path).casefold(),
        )
        if not wav_paths:
            raise ValueError(f"no WAV files found in directory: {source_path}")
        return [
            {"path": str(path.resolve()), "language": default_language}
            for path in wav_paths
        ]

    raw_items, base_dir = _json_list(source)
    if not raw_items:
        raise ValueError("--wavs list is empty")

    items: list[dict[str, str]] = []
    for index, raw_item in enumerate(raw_items):
        language = default_language
        if isinstance(raw_item, str):
            raw_path = raw_item
        elif isinstance(raw_item, dict):
            raw_path = raw_item.get("path")
            if raw_item.get("language") is not None:
                language = raw_item["language"]
        else:
            raise ValueError(f"--wavs item {index} must be a path string or object")

        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ValueError(f"--wavs item {index} has no non-empty 'path'")
        if not isinstance(language, str) or not language.strip():
            raise ValueError(f"--wavs item {index} has an invalid 'language'")

        wav_path = Path(raw_path).expanduser()
        if not wav_path.is_absolute():
            wav_path = base_dir / wav_path
        items.append({"path": str(wav_path.resolve()), "language": language.strip()})
    return items


def audio_for_pipeline(path: Path) -> list[float]:
    wav, sample_rate = sf.read(path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sample_rate <= 0:
        raise ValueError(f"invalid sample rate: {sample_rate}")
    if sample_rate != TARGET_SAMPLE_RATE:
        wav = resample_poly(wav, TARGET_SAMPLE_RATE, sample_rate)
    wav = np.asarray(wav, dtype=np.float32)
    if wav.size == 0:
        raise ValueError("WAV contains no audio samples")
    return wav.tolist()


def genai_version(genai: Any) -> str | None:
    getter = getattr(genai, "get_version", None)
    if callable(getter):
        try:
            return str(getter())
        except Exception:  # noqa: BLE001
            pass
    module_version = getattr(genai, "__version__", None)
    if module_version:
        return str(module_version)
    try:
        return version("openvino-genai")
    except PackageNotFoundError:
        return None


def error_text(exc: BaseException) -> str:
    return "".join(traceback.format_exception_only(type(exc), exc)).strip()


def write_report(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run(args: argparse.Namespace) -> int:
    model_dir = Path(args.model_dir).expanduser().resolve()
    cache_dir = Path(args.cache_dir).expanduser().resolve()
    out_path = Path(args.out).expanduser().resolve()

    report: dict[str, Any] = {
        "model_dir": str(model_dir),
        "device": args.device,
        "genai_version": None,
        "load_seconds": None,
        "results": [],
    }

    try:
        items = load_wav_items(args.wavs, args.language)
    except Exception as exc:  # noqa: BLE001
        report["error"] = error_text(exc)
        try:
            write_report(out_path, report)
        except OSError as write_exc:
            print(f"failed to write {out_path}: {write_exc}", file=sys.stderr, flush=True)
        print(report["error"], file=sys.stderr, flush=True)
        return 1

    pipe = None
    init_error: str | None = None
    try:
        import openvino_genai as genai

        report["genai_version"] = genai_version(genai)
        cache_dir.mkdir(parents=True, exist_ok=True)
        load_start = time.perf_counter()
        pipe = genai.ASRPipeline(
            str(model_dir),
            args.device,
            CACHE_DIR=str(cache_dir),
        )
        report["load_seconds"] = round(time.perf_counter() - load_start, 6)
        print(
            f"ASR pipeline ready on {args.device} in {report['load_seconds']:.3f}s",
            flush=True,
        )
    except Exception as exc:  # noqa: BLE001
        init_error = error_text(exc)
        print(f"ASR pipeline initialization failed: {init_error}", file=sys.stderr, flush=True)

    failed = init_error is not None
    for index, item in enumerate(items, start=1):
        path_text = item["path"]
        language = item["language"]
        result_item: dict[str, Any] = {
            "path": path_text,
            "language": language,
            "transcript": None,
            "seconds": None,
        }
        start = time.perf_counter()
        try:
            if pipe is None:
                raise RuntimeError(init_error or "ASR pipeline is unavailable")
            audio = audio_for_pipeline(Path(path_text))
            generated = pipe.generate(
                audio,
                language=language,
                max_new_tokens=MAX_NEW_TOKENS,
            )
            transcript = str(generated).strip()
            if transcript.startswith("[ERROR]"):
                raise RuntimeError(transcript)
            result_item["transcript"] = transcript
            status = transcript
        except Exception as exc:  # noqa: BLE001
            failed = True
            result_item["error"] = error_text(exc)
            status = result_item["error"]
        finally:
            result_item["seconds"] = round(time.perf_counter() - start, 6)

        report["results"].append(result_item)
        print(
            f"[{index}/{len(items)}] {path_text}: {result_item['seconds']:.3f}s: {status}",
            flush=True,
        )

    try:
        write_report(out_path, report)
    except OSError as exc:
        print(f"failed to write {out_path}: {exc}", file=sys.stderr, flush=True)
        return 1

    print(f"report -> {out_path}", flush=True)
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
