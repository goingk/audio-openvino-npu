"""Qwen3-TTS-12Hz-0.6B-Base voice cloning synthesis.

Default reference voice follows AGENTS.md: Voice Repository/八重神子.wav,
with its transcript stored in assets/reference.json.

Device policy: XPU (Intel Arc) first with bfloat16; on failure retry XPU with
float32, then fall back to CPU float32. CPU uses float32 to match the ASR
benchmark convention. Attention uses SDPA (flash-attn is CUDA-only).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models" / "Qwen3-TTS-12Hz-0.6B-Base"
REFERENCE_META = ROOT / "assets" / "reference.json"


def load_reference_defaults():
    meta = json.loads(REFERENCE_META.read_text(encoding="utf-8"))
    return str(ROOT / meta["audio"]), meta["text"]


def xpu_available():
    try:
        return bool(torch.xpu.is_available())
    except Exception:
        return False


def resolve_candidates(device):
    """Return ordered (device, dtype) attempts for the requested device."""
    cpu = ("cpu", torch.float32)
    if device == "cpu":
        return [cpu]
    if device == "xpu":
        return [("xpu", torch.bfloat16), ("xpu", torch.float32), cpu]
    # auto
    if xpu_available():
        return [("xpu", torch.bfloat16), ("xpu", torch.float32), cpu]
    return [cpu]


def load_and_generate(device, dtype, text, language, ref_audio, ref_text):
    from qwen_tts import Qwen3TTSModel

    start = time.perf_counter()
    model = Qwen3TTSModel.from_pretrained(
        str(MODEL_DIR),
        device_map=device,
        dtype=dtype,
        attn_implementation="sdpa",
    )
    load_seconds = time.perf_counter() - start

    start = time.perf_counter()
    wavs, sr = model.generate_voice_clone(
        text=text,
        language=language,
        ref_audio=ref_audio,
        ref_text=ref_text,
    )
    gen_seconds = time.perf_counter() - start
    return wavs, sr, load_seconds, gen_seconds


def run_with_fallback(device, text, language, ref_audio, ref_text):
    candidates = resolve_candidates(device)
    last_error = None
    for attempt_device, attempt_dtype in candidates:
        label = f"{attempt_device}/{str(attempt_dtype).split('.')[-1]}"
        try:
            print(f"[attempt] {label}", flush=True)
            wavs, sr, load_s, gen_s = load_and_generate(
                attempt_device, attempt_dtype, text, language, ref_audio, ref_text
            )
            return wavs, sr, load_s, gen_s, attempt_device, attempt_dtype
        except Exception as exc:  # noqa: BLE001 - intentional broad fallback
            last_error = exc
            print(f"[fallback] {label} failed: {exc}", file=sys.stderr, flush=True)
    raise RuntimeError(f"All device attempts failed. Last error: {last_error}")


def main():
    default_ref_audio, default_ref_text = load_reference_defaults()
    parser = argparse.ArgumentParser(description="Qwen3-TTS voice clone synthesis")
    parser.add_argument("--device", choices=["auto", "xpu", "cpu"], default="auto")
    parser.add_argument("--text", required=True)
    parser.add_argument("--language", default="Chinese")
    parser.add_argument("--ref-audio", default=default_ref_audio)
    parser.add_argument("--ref-text", default=default_ref_text)
    parser.add_argument("--out", default=str(ROOT / "outputs" / "output.wav"))
    args = parser.parse_args()

    wavs, sr, load_s, gen_s, used_device, used_dtype = run_with_fallback(
        args.device, args.text, args.language, args.ref_audio, args.ref_text
    )

    audio = np.asarray(wavs[0], dtype=np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    duration = len(audio) / sr
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out_path, audio, sr)

    finite = bool(np.isfinite(audio).all())
    rtf = gen_s / duration if duration > 0 else float("inf")
    print(
        json.dumps(
            {
                "out": str(out_path),
                "device": used_device,
                "dtype": str(used_dtype).split(".")[-1],
                "sample_rate": sr,
                "audio_seconds": round(duration, 3),
                "model_load_seconds": round(load_s, 3),
                "generate_seconds": round(gen_s, 3),
                "rtf": round(rtf, 3),
                "finite_samples": finite,
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )
    if not finite or duration <= 1.0:
        print("[warn] output failed sanity check (non-finite or <=1s)", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
