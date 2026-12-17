"""Profile stage-level latency inside Qwen3TTSModel.generate_voice_clone().

The library is used as-is: every measurement boundary is a monkeypatched
instance method (no site-packages edits). On XPU each boundary is bracketed by
``torch.xpu.synchronize()`` so async kernel dispatch cannot leak across stages.

Stages (nested stages are marked):
  ref_audio_encode      speech_tokenizer.encode(ref wav)            (48k -> 24k codes)
  speaker_embedding     model.extract_speaker_embedding()
  prompt_build          remainder of create_voice_clone_prompt()
  text_tokenize         processor() calls (overlaps other stages)
  model_generate        Qwen3TTSForConditionalGeneration.generate()
    speaker_prompt      generate_speaker_prompt()
    icl_prompt          generate_icl_prompt()
    talker_generate     Qwen3TTSTalkerForConditionalGeneration.generate()  [nested]
      code_predictor    code_predictor.generate() x frames              [nested]
  codes_concat          cat(ref_code, new_code) before decode
  tokenizer_decode      speech_tokenizer.decode(chunked_decode)

Usage (run one backend per process, results are merged into one JSON):
  python profile_stages.py --device xpu
  python profile_stages.py --device cpu
"""
import argparse
import functools
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models" / "Qwen3-TTS-12Hz-0.6B-Base"
OUT_JSON = Path(__file__).resolve().parent / "profile_stages_result.json"
TEXT = "今天天气真不错，我们下午一起去公园散步吧。"
LANGUAGE = "Chinese"


def load_reference():
    meta = json.loads((ROOT / "assets" / "reference.json").read_text(encoding="utf-8"))
    return str(ROOT / meta["audio"]), meta["text"]


class StageTimer:
    """Accumulates per-stage wall time with a device sync on both edges."""

    def __init__(self, device: str):
        self.device = device
        self.data = {}

    def sync(self):
        if self.device == "xpu" and torch.xpu.is_available():
            torch.xpu.synchronize()

    def add(self, name: str, seconds: float) -> None:
        item = self.data.setdefault(name, {"seconds": 0.0, "calls": 0})
        item["seconds"] += seconds
        item["calls"] += 1

    def reset(self):
        self.data = {}

    def wrap(self, obj, attr: str, name: str):
        original = getattr(obj, attr)

        @functools.wraps(original)
        def timed(*args, **kwargs):
            self.sync()
            start = perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                self.sync()
                self.add(name, perf_counter() - start)

        setattr(obj, attr, timed)
        return original

    def seconds(self, name: str) -> float:
        return self.data.get(name, {}).get("seconds", 0.0)

    def calls(self, name: str) -> int:
        return self.data.get(name, {}).get("calls", 0)


def build(wrapper, timer: StageTimer):
    conditional = wrapper.model
    timer.wrap(wrapper, "create_voice_clone_prompt", "prompt_total")
    timer.wrap(wrapper, "_tokenize_texts", "text_tokenize")
    timer.wrap(conditional.speech_tokenizer, "encode", "ref_audio_encode")
    timer.wrap(conditional, "extract_speaker_embedding", "speaker_embedding")
    timer.wrap(conditional, "generate", "model_generate")
    timer.wrap(conditional, "generate_speaker_prompt", "speaker_prompt")
    timer.wrap(conditional, "generate_icl_prompt", "icl_prompt")
    timer.wrap(conditional.talker, "generate", "talker_generate")
    timer.wrap(conditional.talker.code_predictor, "generate", "code_predictor")
    timer.wrap(conditional.speech_tokenizer, "decode", "tokenizer_decode")


def summarize(total: float, timer: StageTimer, audio_seconds: float, frames: int) -> dict:
    s = timer.seconds

    def pct(x: float) -> float:
        return round(100.0 * x / total, 2) if total > 0 else 0.0

    prompt_total = s("prompt_total")
    ref_encode = s("ref_audio_encode")
    speaker = s("speaker_embedding")
    model_gen = s("model_generate")
    talker = s("talker_generate")
    code_pred = s("code_predictor")
    decode = s("tokenizer_decode")
    prompt_build = prompt_total - ref_encode - speaker
    talker_other = talker - code_pred
    model_gen_other = model_gen - talker - s("speaker_prompt") - s("icl_prompt")
    return {
        "total_seconds": round(total, 3),
        "audio_seconds": round(audio_seconds, 3),
        "rtf": round(total / audio_seconds, 3) if audio_seconds else None,
        "frames": frames,
        "stages": {
            "ref_audio_encode": {"seconds": round(ref_encode, 3), "pct": pct(ref_encode), "calls": timer.calls("ref_audio_encode")},
            "speaker_embedding": {"seconds": round(speaker, 3), "pct": pct(speaker), "calls": timer.calls("speaker_embedding")},
            "prompt_build": {"seconds": round(prompt_build, 3), "pct": pct(prompt_build), "calls": timer.calls("prompt_total")},
            "text_tokenize_overlap": {"seconds": round(s("text_tokenize"), 3), "pct": pct(s("text_tokenize")), "calls": timer.calls("text_tokenize")},
            "model_generate": {"seconds": round(model_gen, 3), "pct": pct(model_gen), "calls": timer.calls("model_generate")},
            "talker_generate": {"seconds": round(talker, 3), "pct": pct(talker), "calls": timer.calls("talker_generate")},
            "code_predictor": {"seconds": round(code_pred, 3), "pct": pct(code_pred), "calls": timer.calls("code_predictor")},
            "tokenizer_decode": {"seconds": round(decode, 3), "pct": pct(decode), "calls": timer.calls("tokenizer_decode")},
        },
        "derived": {
            "prompt_build_excl_encode_and_spk": round(prompt_build, 3),
            "talker_decode_loop_excl_code_predictor": round(talker_other, 3),
            "talker_decode_loop_excl_code_predictor_pct": pct(talker_other),
            "code_predictor_share_of_talker_pct": round(100.0 * code_pred / talker, 2) if talker else None,
            "code_predictor_ms_per_call": round(1000.0 * code_pred / timer.calls("code_predictor"), 2) if timer.calls("code_predictor") else None,
            "model_generate_prompt_assembly_and_stack": round(model_gen_other, 3),
            "model_generate_prompt_assembly_pct": pct(model_gen_other),
            "wrapper_other_seconds": round(total - prompt_total - model_gen, 3),
        },
    }


def audio_stats(wavs) -> dict:
    audio = np.asarray(wavs[0], dtype=np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = audio.reshape(-1)
    return {
        "samples": int(audio.size),
        "rms": round(float(np.sqrt(np.mean(audio**2))), 6),
        "peak": round(float(np.max(np.abs(audio))), 6),
        "finite": bool(np.isfinite(audio).all()),
    }


def run_device(device: str, runs: int, ref_audio: str, ref_text: str) -> dict:
    from qwen_tts import Qwen3TTSModel

    dtype = torch.bfloat16 if device == "xpu" else torch.float32
    print(f"[{device}] loading model {dtype}...", flush=True)
    start = perf_counter()
    wrapper = Qwen3TTSModel.from_pretrained(
        str(MODEL_DIR), device_map=device, dtype=dtype, attn_implementation="sdpa"
    )
    load_seconds = perf_counter() - start
    print(f"[{device}] loaded in {load_seconds:.3f}s", flush=True)

    timer = StageTimer(device)
    build(wrapper, timer)

    if device == "xpu":
        timer.sync()
        start = perf_counter()
        for _ in range(20):
            timer.sync()
        sync_ms = 1000.0 * (perf_counter() - start) / 20
    else:
        sync_ms = 0.0
    print(f"[{device}] sync overhead ~{sync_ms:.3f} ms/call", flush=True)

    records = []
    for index in range(runs):
        timer.reset()
        timer.sync()
        start = perf_counter()
        wavs, sr = wrapper.generate_voice_clone(
            text=TEXT, language=LANGUAGE, ref_audio=ref_audio, ref_text=ref_text
        )
        timer.sync()
        elapsed = perf_counter() - start
        stats = audio_stats(wavs)
        audio_seconds = stats["samples"] / sr
        summary = summarize(elapsed, timer, audio_seconds, timer.calls("code_predictor"))
        summary["run"] = index + 1
        summary["kind"] = "warmup/compile" if (device == "xpu" and index == 0) else "steady"
        summary["audio"] = stats
        summary["sample_rate"] = sr
        records.append(summary)
        print(
            f"[{device}] run {index + 1} ({summary['kind']}): {elapsed:.3f}s "
            f"audio={audio_seconds:.3f}s rtf={summary['rtf']} "
            f"talker={timer.seconds('talker_generate'):.3f}s "
            f"code_pred={timer.seconds('code_predictor'):.3f}s "
            f"decode={timer.seconds('tokenizer_decode'):.3f}s",
            flush=True,
        )
        for name, item in summary["stages"].items():
            print(f"    {name:26s} {item['seconds']:8.3f}s {item['pct']:6.2f}%", flush=True)

    result = {
        "device": device.upper(),
        "dtype": str(dtype).split(".")[-1],
        "model_load_seconds": round(load_seconds, 3),
        "attn_implementation": "sdpa",
        "sync_overhead_ms_per_call": round(sync_ms, 3),
        "runs": records,
    }

    del wrapper
    if device == "xpu":
        torch.xpu.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["xpu", "cpu"], required=True)
    parser.add_argument("--runs", type=int, default=None, help="XPU defaults to 2, CPU to 1")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    torch.set_num_threads(max(1, torch.get_num_threads()))

    runs = args.runs if args.runs is not None else (2 if args.device == "xpu" else 1)
    ref_audio, ref_text = load_reference()
    result = run_device(args.device, runs, ref_audio, ref_text)

    payload = {}
    if OUT_JSON.exists():
        try:
            payload = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            payload = {}
    payload.setdefault("text", TEXT)
    payload.setdefault("language", LANGUAGE)
    payload.setdefault("reference_audio", ref_audio)
    payload.setdefault("reference_text", ref_text)
    payload["torch_version"] = torch.__version__
    payload["platform"] = platform.platform()
    payload["torch_threads"] = torch.get_num_threads()
    payload["updated_at"] = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    payload["measurement_notes"] = {
        "sync": "XPU: torch.xpu.synchronize() on both edges of every measured stage (~0.04-0.07 ms per sync).",
        "variance": "Shared machine: identical 57-62 frame utterances measured 11.1-19.0 s total across passes; stage *percentages* and per-frame costs are stable, absolute seconds are not.",
        "overlap": "talker_generate is nested inside model_generate; code_predictor is nested inside talker_generate. text_tokenize overlaps other stages and is listed for visibility only.",
    }
    payload.setdefault("backends", {})[args.device] = result
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{args.device}] written -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
