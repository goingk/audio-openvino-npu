"""ASR regression guard for the Qwen3-TTS NPU task (infopt run tts-npu-20261114).

Reads ASR models/sample read-only from D:/project/audio/asr. All caches and
outputs stay inside the TTS run directory. Runs the untouched openvino-pre
stack: no TTS-local GenAI on sys.path, no environment DLL replacement.

Modes (one process per mode; the orchestrator runs them sequentially):
  inventory  versions + SHA-256 of runtime DLLs, ASR IR, sample, sentence set
  npu-cold   fresh cache: load (cold compile) + 1 warmup + 50 timed
  npu-hot    same cache, fresh process: load + 1 warmup + 50 timed
  cpu        fresh cache: load + 1 warmup + 10 timed
  gpu        fresh cache: load + 1 warmup + 10 timed
  overlimit  20 s concatenated sample, MAX_PROMPT_LEN=192, expect [ERROR]

Usage: python -I -B -X utf8 benchmark/asr_guard.py --mode <mode>
       --run-dir <run root> [--out <report.json>]
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import time
import traceback
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import psutil
import soundfile as sf
from scipy.signal import resample_poly

ASR_ROOT = Path("D:/project/audio/asr")
MODEL_DIR = ASR_ROOT / "models" / "Qwen3-ASR-0.6B-ov-int4"
SAMPLE = ASR_ROOT / "benchmark" / "sample.wav"
SENTENCES = ASR_ROOT / "runs" / "asr-infopt-20261114" / "validation" / "quality_sentences.json"
EXPECTED_TEXT = "今天天气不错，我们一起测试语音识别模型的运行速度。这个测试会比较不同的推理后端。"
MAX_PROMPT_LEN = 192
MAX_NEW_TOKENS = 128
LANGUAGE = "Chinese"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pkg_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def loaded_modules():
    """Absolute paths of loaded OpenVINO/GenAI/Tokenizers binaries."""
    out = {}
    try:
        proc = psutil.Process()
        for m in proc.memory_maps():
            p = m.path.replace("\\", "/")
            low = p.lower()
            if low.endswith((".dll", ".pyd")) and any(
                k in low for k in ("openvino", "tokenizers")
            ):
                out[p] = sha256(p)
    except Exception as exc:  # noqa: BLE001
        out["error"] = str(exc)
    return out


def environment_record():
    import openvino as ov
    import openvino_genai as genai

    sp = Path(sys.prefix) / "Lib" / "site-packages"
    files = {
        "genai_dll": sp / "openvino_genai" / "openvino_genai.dll",
        "genai_pyd": next(iter(sorted(sp.glob("openvino_genai/py_openvino_genai*.pyd"))), None),
        "tokenizers_dll": sp / "openvino_tokenizers" / "lib" / "openvino_tokenizers.dll",
        "npu_plugin": sp / "openvino" / "libs" / "openvino_intel_npu_plugin.dll",
        "openvino_dll": sp / "openvino" / "libs" / "openvino.dll",
    }
    hashes = {}
    for key, path in files.items():
        hashes[key] = {"path": str(path), "sha256": sha256(path)} if path and path.exists() else None
    ir = {}
    for p in sorted(MODEL_DIR.rglob("*")):
        if p.is_file():
            ir[str(p.relative_to(MODEL_DIR))] = {"bytes": p.stat().st_size, "sha256": sha256(p)}
    return {
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "openvino_version": ov.__version__,
        "openvino_genai_version": genai.get_version(),
        "openvino_tokenizers_version": pkg_version("openvino-tokenizers"),
        "genai_module_file": genai.__file__,
        "runtime_file_hashes": hashes,
        "asr_model_dir": str(MODEL_DIR),
        "asr_ir_files": ir,
        "sample_sha256": sha256(SAMPLE),
        "quality_sentences_sha256": sha256(SENTENCES),
        "expected_text": EXPECTED_TEXT,
        "max_prompt_len": MAX_PROMPT_LEN,
        "max_new_tokens": MAX_NEW_TOKENS,
        "language": LANGUAGE,
    }


def load_audio_16k():
    wav, sr = sf.read(SAMPLE, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    wav = resample_poly(wav, 16000, sr).astype(np.float32)
    return wav


def timed_device(mode, device, run_dir, warmup, runs):
    import openvino_genai as genai

    # npu-hot reuses the npu-cold cache (warm restart); other modes get their own.
    cache_key = "npu-cold" if mode == "npu-hot" else mode
    cache_dir = run_dir / "asr-guard" / "cache" / cache_key
    cache_dir.mkdir(parents=True, exist_ok=True)
    props = {"CACHE_DIR": str(cache_dir)}
    if device == "NPU":
        props["MAX_PROMPT_LEN"] = MAX_PROMPT_LEN
    report = {"mode": mode, "device": device, "cache_dir": str(cache_dir),
              "cache_files_before": sorted(p.name for p in cache_dir.iterdir()),
              "warmup_runs": warmup, "timed_runs": runs, "status": "error", "stage": "init"}
    audio = load_audio_16k().tolist()
    start = time.perf_counter()
    pipe = genai.ASRPipeline(str(MODEL_DIR), device, **props)
    report["load_seconds"] = time.perf_counter() - start
    print(f"[{mode}] load {report['load_seconds']:.3f}s", flush=True)
    seconds, texts = [], []
    for i in range(warmup + runs):
        report["stage"] = f"generate_{i}"
        start = time.perf_counter()
        result = pipe.generate(audio, language=LANGUAGE, max_new_tokens=MAX_NEW_TOKENS)
        elapsed = time.perf_counter() - start
        text = str(result).strip()
        if i < warmup:
            report["warmup_seconds"] = elapsed
            report["warmup_text"] = text
        else:
            seconds.append(elapsed)
            texts.append(text)
        if i < warmup or i == warmup + runs - 1 or (i - warmup) % 10 == 0:
            print(f"[{mode}] run {i}: {elapsed:.3f}s", flush=True)
    arr = np.asarray(seconds)
    report.update({
        "seconds": seconds,
        "texts": texts,
        "p50_seconds": float(np.percentile(arr, 50)),
        "p95_seconds": float(np.percentile(arr, 95)),
        "all_texts_match": all(t == EXPECTED_TEXT for t in texts),
        "distinct_texts": sorted(set(texts)),
        "stage": "done",
        "status": "ok",
    })
    return report


def overlimit(run_dir):
    import openvino_genai as genai

    cache_dir = run_dir / "asr-guard" / "cache" / "npu-cold"
    if not any(cache_dir.iterdir()):
        raise RuntimeError("overlimit mode requires the npu-cold cache; run npu-cold first")
    wav = load_audio_16k()
    long = np.concatenate([wav, wav])[: 16000 * 20]
    report = {"mode": "overlimit", "device": "NPU", "audio_seconds": len(long) / 16000,
              "max_prompt_len": MAX_PROMPT_LEN, "status": "error", "stage": "init"}
    pipe = genai.ASRPipeline(str(MODEL_DIR), "NPU", CACHE_DIR=str(cache_dir), MAX_PROMPT_LEN=MAX_PROMPT_LEN)
    report["stage"] = "generate"
    result = pipe.generate(long.tolist(), language=LANGUAGE, max_new_tokens=MAX_NEW_TOKENS)
    text = str(result).strip()
    report["text"] = text
    report["status"] = "ok" if text.startswith("[ERROR]") else "unexpected_success"
    report["stage"] = "done"
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True,
                        choices=["inventory", "npu-cold", "npu-hot", "cpu", "gpu", "overlimit"])
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    run_dir = Path(args.run_dir)
    out_dir = run_dir / "asr-guard"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out) if args.out else out_dir / f"{args.mode}.json"

    report = {"mode": args.mode, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    exit_code = 0
    try:
        if args.mode == "inventory":
            report.update(environment_record())
            report["status"] = "ok"
        elif args.mode == "npu-cold":
            report.update(timed_device(args.mode, "NPU", run_dir, 1, 50))
        elif args.mode == "npu-hot":
            report.update(timed_device(args.mode, "NPU", run_dir, 1, 50))
        elif args.mode == "cpu":
            report.update(timed_device(args.mode, "CPU", run_dir, 1, 10))
        elif args.mode == "gpu":
            report.update(timed_device(args.mode, "GPU", run_dir, 1, 10))
        elif args.mode == "overlimit":
            report.update(overlimit(run_dir))
        report["loaded_binaries"] = loaded_modules()
    except Exception:
        report["error"] = traceback.format_exc()
        report["status"] = "error"
        exit_code = 1
        print(report["error"], flush=True)
    finally:
        try:
            mi = psutil.Process().memory_info()
            report["peak_working_set_mb"] = getattr(mi, "peak_wset", mi.rss) / 1e6
        except Exception:  # noqa: BLE001
            pass
        report["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"report -> {out_path} status={report.get('status')}", flush=True)
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
