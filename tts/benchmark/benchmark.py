"""Benchmark Qwen3-TTS-12Hz-0.6B-Base voice cloning on XPU and CPU.

Method mirrors the ASR project benchmark: fixed Chinese sentence + fixed
reference audio (Voice Repository/八重神子.wav per AGENTS.md), one warmup run
then three timed end-to-end generate_voice_clone calls per backend. Model load
time is recorded separately and excluded from generation timings. RTF =
generation time / output audio duration. XPU uses bfloat16 (float32 retry on
failure); CPU uses float32.
"""
import argparse
import json
import platform
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "Qwen3-TTS-12Hz-0.6B-Base"
TEXT = "今天天气真不错，我们下午一起去公园散步吧。"
LANGUAGE = "Chinese"
WARMUP_RUNS = 1
MEASURED_RUNS = 3


def load_reference():
    meta = json.loads((ROOT / "assets" / "reference.json").read_text(encoding="utf-8"))
    return str(ROOT / meta["audio"]), meta["text"]


def xpu_available():
    try:
        return bool(torch.xpu.is_available())
    except Exception:
        return False


def sync(device):
    if device == "xpu":
        torch.xpu.synchronize()


def generate_once(model, ref_audio, ref_text, device):
    sync(device)
    start = perf_counter()
    wavs, sr = model.generate_voice_clone(
        text=TEXT, language=LANGUAGE, ref_audio=ref_audio, ref_text=ref_text
    )
    sync(device)
    elapsed = perf_counter() - start
    audio = np.asarray(wavs[0], dtype=np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return elapsed, audio, sr


def benchmark_backend(name, dtype, ref_audio, ref_text):
    from qwen_tts import Qwen3TTSModel

    print(f"[{name}] loading model ({dtype})...", flush=True)
    start = perf_counter()
    model = Qwen3TTSModel.from_pretrained(
        str(MODEL_DIR),
        device_map=name,
        dtype=dtype,
        attn_implementation="sdpa",
    )
    load_seconds = perf_counter() - start
    print(f"[{name}] loaded in {load_seconds:.3f}s", flush=True)

    seconds, durations, rtfs = [], [], []
    last_audio, last_sr = None, None
    for index in range(WARMUP_RUNS + MEASURED_RUNS):
        elapsed, audio, sr = generate_once(model, ref_audio, ref_text, name)
        duration = len(audio) / sr
        kind = "warmup" if index < WARMUP_RUNS else "measured"
        print(
            f"[{name}] {kind} run {index}: {elapsed:.3f}s, audio {duration:.3f}s, RTF {elapsed / duration:.3f}",
            flush=True,
        )
        if index >= WARMUP_RUNS:
            seconds.append(elapsed)
            durations.append(duration)
            rtfs.append(elapsed / duration)
            last_audio, last_sr = audio, sr

    wav_path = ROOT / "benchmark" / f"{name}_benchmark.wav"
    sf.write(wav_path, last_audio, last_sr)
    report = {
        "backend": "PyTorch",
        "device": name.upper(),
        "precision": str(dtype).split(".")[-1],
        "torch_version": torch.__version__,
        "text": TEXT,
        "language": LANGUAGE,
        "reference_audio": ref_audio,
        "warmup_runs": WARMUP_RUNS,
        "measured_runs": MEASURED_RUNS,
        "model_load_seconds": round(load_seconds, 3),
        "seconds": [round(s, 3) for s in seconds],
        "audio_seconds": [round(d, 3) for d in durations],
        "median_seconds": round(float(np.median(seconds)), 3),
        "median_audio_seconds": round(float(np.median(durations)), 3),
        "median_rtf": round(float(np.median(rtfs)), 3),
        "sample_rate": last_sr,
        "torch_threads": torch.get_num_threads(),
        "wav": str(wav_path),
    }
    out_json = ROOT / "benchmark" / f"{name}_result.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{name}] report -> {out_json}", flush=True)
    del model
    if name == "xpu":
        torch.xpu.empty_cache()
    return report


def main():
    parser = argparse.ArgumentParser(description="Qwen3-TTS backend benchmark")
    parser.add_argument("--device", choices=["all", "xpu", "cpu"], default="all")
    args = parser.parse_args()

    ref_audio, ref_text = load_reference()
    reports = {}

    want_xpu = args.device in ("all", "xpu")
    if want_xpu:
        if xpu_available():
            try:
                reports["xpu"] = benchmark_backend("xpu", torch.bfloat16, ref_audio, ref_text)
            except Exception as exc:  # noqa: BLE001
                print(f"[xpu] bfloat16 failed: {exc}; retrying float32", file=sys.stderr, flush=True)
                try:
                    reports["xpu"] = benchmark_backend("xpu", torch.float32, ref_audio, ref_text)
                except Exception as exc2:  # noqa: BLE001
                    reason = f"bfloat16: {exc}; float32: {exc2}"
                    print(f"[xpu] unavailable for benchmark: {reason}", file=sys.stderr, flush=True)
                    (ROOT / "benchmark" / "xpu_skipped.json").write_text(
                        json.dumps({"skipped": True, "reason": reason}, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )
        else:
            reason = "torch.xpu.is_available() is False"
            print(f"[xpu] skipped: {reason}", file=sys.stderr, flush=True)
            (ROOT / "benchmark" / "xpu_skipped.json").write_text(
                json.dumps({"skipped": True, "reason": reason, "torch_version": torch.__version__}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

    if args.device in ("all", "cpu"):
        reports["cpu"] = benchmark_backend("cpu", torch.float32, ref_audio, ref_text)

    print(json.dumps({k: {"median_seconds": v["median_seconds"], "median_rtf": v["median_rtf"]} for k, v in reports.items()}, indent=2), flush=True)


if __name__ == "__main__":
    main()
