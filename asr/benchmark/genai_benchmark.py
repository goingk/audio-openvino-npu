"""Benchmark Qwen3-ASR through the official OpenVINO GenAI ASRPipeline.

Shared by the stable stack (conda env qwen3-asr) and the PR-preview stack
(conda env openvino-pre). Results are written to
benchmark/genai_<label>_<device>_result.json; failures record the stage and
the full traceback instead of aborting silently.

Pipeline properties can be passed with repeated --prop KEY=VALUE options, for
example --prop MAX_PROMPT_LEN=256.
"""
import argparse
import json
import os
from pathlib import Path
import platform
from time import perf_counter
import traceback

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import psutil
import soundfile as sf
from scipy.signal import resample_poly

import openvino as ov
import openvino_genai as ov_genai

REFERENCE_TEXT = "今天天气不错。我们一起测试语音识别模型的运行速度。这个测试会比较不同的推理后端。"

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--device", default="CPU")
parser.add_argument("--label", default="stable",
                    help="stack identifier, e.g. stable or preview")
parser.add_argument("--model-dir", default=None,
                    help="exported OpenVINO IR directory")
parser.add_argument("--max-new-tokens", type=int, default=128)
parser.add_argument("--language", default="Chinese")
parser.add_argument("--runs", type=int, default=3, help="timed runs after one warmup")
parser.add_argument("--prop", action="append", default=None, metavar="KEY=VALUE",
                    help="extra ASRPipeline keyword argument; may be repeated")
args = parser.parse_args()


def parse_pipeline_props(items):
    props = {}
    for item in items or []:
        key, raw_value = item.split("=", 1)
        try:
            value = json.loads(raw_value)
        except json.JSONDecodeError:
            value = raw_value
        else:
            if not isinstance(value, (int, float, bool, str)):
                value = raw_value
        props[key] = value
    return props


pipeline_props = parse_pipeline_props(args.prop)
root = Path(__file__).resolve().parent.parent
model_dir = Path(args.model_dir) if args.model_dir else root / "models" / "Qwen3-ASR-0.6B-ov-fp16"
cache_dir = Path(__file__).resolve().parent / "ov_cache" / f"{args.label}_{args.device.lower()}"
out_path = Path(__file__).resolve().parent / f"genai_{args.label}_{args.device.lower()}_result.json"
device_key = args.device.lower()


def version_of(name):
    from importlib.metadata import PackageNotFoundError, version
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def dir_bytes(path):
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def extract_perf(result):
    perf = {}
    metrics = getattr(result, "perf_metrics", None)
    if metrics is None:
        return perf
    getters = {
        "load_ms": "get_load_time",
        "generate_ms": "get_generate_duration",
        "encode_ms": "get_encode_inference_duration",
        "ttft_ms": "get_ttft",
        "decode_ms": "get_decode_inference_duration",
        "tpot_ms_per_token": "get_tpot",
        "throughput_tokens_per_s": "get_throughput",
    }
    for key, getter in getters.items():
        fn = getattr(metrics, getter, None)
        if fn is None:
            continue
        try:
            value = fn()
        except Exception:
            continue
        mean = getattr(value, "mean", None)
        if mean is None:
            perf[key] = float(value)
        else:
            perf[key] = {"mean": float(mean), "std": float(getattr(value, "std", 0.0))}
    return perf


report = {
    "backend": "openvino-genai",
    "label": args.label,
    "device": args.device,
    "precision": "float16",
    "model_dir": str(model_dir),
    "cache_dir": str(cache_dir),
    "language": args.language,
    "max_new_tokens": args.max_new_tokens,
    "pipeline_props": pipeline_props,
    "warmup_runs": 1,
    "python_version": platform.python_version(),
    "openvino_version": ov.__version__,
    "openvino_genai_version": getattr(ov_genai, "__version__", version_of("openvino-genai")),
    "openvino_tokenizers_version": version_of("openvino-tokenizers"),
    "status": "error",
    "stage": "start",
}

try:
    wav, sample_rate = sf.read(Path(__file__).resolve().parent / "sample.wav", dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    wav = resample_poly(wav, 16000, sample_rate).astype(np.float32)
    duration = len(wav) / 16000
    audio = wav.tolist()
    report["audio_seconds"] = duration

    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_bytes_before = dir_bytes(cache_dir)
    report["cache_bytes_before"] = cache_bytes_before

    report["stage"] = "pipeline_init"
    start = perf_counter()
    pipe = ov_genai.ASRPipeline(
        str(model_dir), args.device, CACHE_DIR=str(cache_dir), **pipeline_props
    )
    load_seconds = perf_counter() - start
    report["model_load_seconds"] = load_seconds
    print(f"[{args.label}/{args.device}] pipeline ready in {load_seconds:.3f}s; audio {duration:.3f}s", flush=True)

    times, texts = [], []
    for index in range(args.runs + 1):
        report["stage"] = f"generate_run_{index}"
        start = perf_counter()
        result = pipe.generate(audio, language=args.language, max_new_tokens=args.max_new_tokens)
        elapsed = perf_counter() - start
        text = str(result).strip()
        print(f"[{args.label}/{args.device}] run {index}: {elapsed:.3f}s: {text}", flush=True)
        if index:
            times.append(elapsed)
            texts.append(text)
        else:
            report["warmup_seconds"] = elapsed
            report["perf_metrics"] = extract_perf(result)

    report.update({
        "seconds": times,
        "median_seconds": float(np.median(times)),
        "median_rtf": float(np.median(times) / duration),
        "texts": texts,
        "text_matches_reference": all(t == REFERENCE_TEXT for t in texts),
        "reference_text": REFERENCE_TEXT,
    })
    report["stage"] = "done"
    report["status"] = "ok"
except Exception:
    report["error"] = traceback.format_exc()
    print(report["error"], flush=True)
finally:
    try:
        report["peak_working_set_mb"] = psutil.Process().memory_info().peak_wset / 1e6
    except AttributeError:
        report["peak_working_set_mb"] = psutil.Process().memory_info().rss / 1e6
    try:
        report["cache_bytes_after"] = dir_bytes(cache_dir)
    except OSError:
        pass
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"report written: {out_path}", flush=True)

raise SystemExit(0 if report["status"] == "ok" else 1)

