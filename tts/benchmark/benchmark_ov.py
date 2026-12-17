"""Benchmark Qwen3-TTS OV GenAI voice cloning on CPU/GPU/NPU.

Protocol matches benchmark.py (PyTorch): fixed Chinese sentence + default
reference voice (Voice Repository/八重神子.wav resampled to 24 kHz), one warmup
then three timed pipe.generate calls, load time recorded separately (cold =
first compile, hot = reload with warm CACHE_DIR). RTF = time / audio duration.

Runtime env: openvino-pre. NPU failures are recorded, not fatal.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import openvino as ov
import openvino_genai as genai
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "Qwen3-TTS-12Hz-0.6B-Base-ov"
TEXT = "今天天气真不错，我们下午一起去公园散步吧。"
LANGUAGE = "Chinese"
SEED = 1234
WARMUP_RUNS = 1
MEASURED_RUNS = 3


def load_reference():
    meta = json.loads((ROOT / "assets" / "reference.json").read_text(encoding="utf-8"))
    audio, sr = sf.read(ROOT / meta["audio"], dtype="float32", always_2d=False)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if sr != 24000:
        audio = resample_poly(audio, 24000, sr).astype(np.float32)
    return ov.Tensor(np.ascontiguousarray(audio, dtype=np.float32)), meta["text"]


def make_config(ref_audio, ref_text):
    return genai.SpeechGenerationConfig(
        language=LANGUAGE, ref_audio=ref_audio, ref_text=ref_text, rng_seed=SEED
    )


def load_pipe(device, cache_dir):
    start = time.perf_counter()
    pipe = genai.Text2SpeechPipeline(str(MODEL_DIR), device, CACHE_DIR=str(cache_dir))
    return pipe, time.perf_counter() - start


def benchmark_device(device, ref_audio, ref_text):
    cache_dir = ROOT / "benchmark" / "ov_cache" / device.lower()
    cache_dir.mkdir(parents=True, exist_ok=True)

    print(f"[{device}] cold load...", flush=True)
    pipe, cold_load = load_pipe(device, cache_dir)
    print(f"[{device}] cold load {cold_load:.3f}s", flush=True)

    seconds, durations, rtfs = [], [], []
    last_audio, last_sr = None, None
    for index in range(WARMUP_RUNS + MEASURED_RUNS):
        start = time.perf_counter()
        result = pipe.generate(TEXT, generation_config=make_config(ref_audio, ref_text))
        elapsed = time.perf_counter() - start
        audio = np.array(result.speeches[0].data, dtype=np.float32).reshape(-1)
        sr = result.output_sample_rate
        duration = len(audio) / sr
        kind = "warmup" if index < WARMUP_RUNS else "measured"
        print(f"[{device}] {kind} run {index}: {elapsed:.3f}s, audio {duration:.3f}s, RTF {elapsed / duration:.3f}", flush=True)
        if index >= WARMUP_RUNS:
            seconds.append(elapsed)
            durations.append(duration)
            rtfs.append(elapsed / duration)
            last_audio, last_sr = audio, sr

    del pipe
    print(f"[{device}] hot reload...", flush=True)
    pipe, hot_load = load_pipe(device, cache_dir)
    del pipe

    wav_path = ROOT / "benchmark" / f"ov_{device.lower()}_benchmark.wav"
    sf.write(wav_path, last_audio, last_sr)
    rms = float(np.sqrt(np.mean(last_audio**2)))
    report = {
        "backend": "openvino_genai",
        "genai_version": genai.get_version(),
        "device": device,
        "text": TEXT,
        "language": LANGUAGE,
        "seed": SEED,
        "warmup_runs": WARMUP_RUNS,
        "measured_runs": MEASURED_RUNS,
        "cold_load_seconds": round(cold_load, 3),
        "hot_load_seconds": round(hot_load, 3),
        "seconds": [round(s, 3) for s in seconds],
        "audio_seconds": [round(d, 3) for d in durations],
        "median_seconds": round(float(np.median(seconds)), 3),
        "median_audio_seconds": round(float(np.median(durations)), 3),
        "median_rtf": round(float(np.median(rtfs)), 3),
        "sample_rate": last_sr,
        "rms": round(rms, 4),
        "finite": bool(np.isfinite(last_audio).all()),
        "wav": str(wav_path),
    }
    out_json = ROOT / "benchmark" / f"ov_{device.lower()}_result.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{device}] report -> {out_json}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description="Qwen3-TTS OV backend benchmark")
    parser.add_argument("--device", default="all", help="all | cpu | gpu | npu")
    args = parser.parse_args()

    ref_audio, ref_text = load_reference()
    devices = ["CPU", "GPU", "NPU"] if args.device == "all" else [args.device.upper()]
    available = ov.Core().available_devices
    summary = {}
    for device in devices:
        if device not in available:
            reason = f"device not in available_devices {available}"
            print(f"[{device}] skipped: {reason}", file=sys.stderr, flush=True)
            (ROOT / "benchmark" / f"ov_{device.lower()}_skipped.json").write_text(
                json.dumps({"skipped": True, "reason": reason}, ensure_ascii=False, indent=2), encoding="utf-8")
            continue
        try:
            report = benchmark_device(device, ref_audio, ref_text)
            summary[device] = {"median_seconds": report["median_seconds"], "median_rtf": report["median_rtf"]}
        except Exception as exc:  # noqa: BLE001
            reason = f"{type(exc).__name__}: {exc}"
            print(f"[{device}] failed: {reason}", file=sys.stderr, flush=True)
            (ROOT / "benchmark" / f"ov_{device.lower()}_skipped.json").write_text(
                json.dumps({"skipped": True, "reason": reason}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
