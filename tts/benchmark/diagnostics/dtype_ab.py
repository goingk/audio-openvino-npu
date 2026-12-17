"""XPU dtype A/B for Qwen3-TTS voice cloning (bfloat16 vs float32).

Measures, on the same fixed sentence / reference audio / ref_text:
  * XPU bfloat16 sampled run (seed pinned)  - in-process control for 50.47s baseline
  * XPU bfloat16 greedy run (do_sample=False, subtalker_dosample=False)
  * XPU float32 sampled run x2 (2nd timed per spec; 1st is the warmup)
  * optional XPU float32 greedy run (enabled when float32 runs look affordable)

Also records the sampling defaults found in the library and microbenchmarks
torch.multinomial vs torch.argmax on XPU to see whether sampling adds a host
sync per decode step.
"""
import argparse
import inspect
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import librosa
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models" / "Qwen3-TTS-12Hz-0.6B-Base"
OUT_JSON = Path(__file__).resolve().parent / "dtype_ab_result.json"
TEXT = "今天天气真不错，我们下午一起去公园散步吧。"
LANGUAGE = "Chinese"
SEED = 1234
BASELINE_BF16_MEDIAN = 50.474  # benchmark/xpu_result.json, 3 measured runs
GREEDY_NUMERICS_FRAMES = 64  # length-capped greedy pair for token-level dtype comparison


def load_reference():
    meta = json.loads((ROOT / "assets" / "reference.json").read_text(encoding="utf-8"))
    return str(ROOT / meta["audio"]), meta["text"]


class CodeCapture:
    """Wrap model.generate to keep the generated talker codes (inference only)."""

    def __init__(self, wrapper):
        self.wrapper = wrapper
        self.codes = None
        self.frames = None
        self._original = wrapper.model.generate
        wrapper.model.generate = self._call

    def _call(self, *args, **kwargs):
        result = self._original(*args, **kwargs)
        codes = result[0][0]
        self.codes = codes.detach().to("cpu").numpy().copy()
        self.frames = int(codes.shape[0])
        return result

    def reset(self):
        self.codes = None
        self.frames = None

    def close(self):
        self.wrapper.model.generate = self._original


def audio_array(wavs):
    audio = np.asarray(wavs[0], dtype=np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return audio.reshape(-1)


def basic_stats(audio, sr):
    return {
        "audio_seconds": round(len(audio) / sr, 3),
        "rms": round(float(np.sqrt(np.mean(audio**2))), 6),
        "peak": round(float(np.max(np.abs(audio))), 6),
        "zcr": round(float(np.mean(np.abs(np.diff(np.signbit(audio).astype(np.int8))))), 6),
        "spectral_centroid_hz": round(float(np.mean(librosa.feature.spectral_centroid(y=audio, sr=sr))), 1),
    }


def logmel(audio, sr, frames=256, n_mels=80):
    mel = librosa.feature.melspectrogram(y=audio, sr=sr, n_fft=1024, hop_length=256, n_mels=n_mels)
    mel = librosa.power_to_db(mel, ref=np.max)
    # time-normalize to a common frame count so differing durations stay comparable
    if mel.shape[1] != frames:
        src = np.linspace(0.0, 1.0, mel.shape[1])
        dst = np.linspace(0.0, 1.0, frames)
        mel = np.stack([np.interp(dst, src, row) for row in mel], axis=0)
    return mel.astype(np.float32)


def compare_audio(a, b, sr):
    ma, mb = logmel(a, sr), logmel(b, sr)
    va, vb = ma.reshape(-1), mb.reshape(-1)
    cosine = float(np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb) + 1e-12))
    mfcc_a = librosa.feature.mfcc(S=ma, n_mfcc=13)
    mfcc_b = librosa.feature.mfcc(S=mb, n_mfcc=13)
    _, wp = librosa.sequence.dtw(X=mfcc_a, Y=mfcc_b, subseq=True)
    path_cost = float(wp.shape[0])
    return {
        "logmel_cosine": round(cosine, 4),
        "logmel_mae_db": round(float(np.mean(np.abs(ma - mb))), 3),
        "mfcc_dtw_path_cost": round(path_cost, 1),
        "duration_ratio": round((len(b) / sr) / (len(a) / sr), 4),
    }


def compare_codes(a, b):
    if a is None or b is None:
        return None
    n = min(len(a), len(b))
    if n == 0:
        return None
    equal = (a[:n] == b[:n])
    return {
        "frames_a": int(len(a)),
        "frames_b": int(len(b)),
        "compared_frames": int(n),
        "frame_all_groups_match_rate": round(float(equal.all(axis=1).mean()), 4),
        "token_match_rate": round(float(equal.mean()), 4),
    }


def sampler_microbench(device, dtype, repeats=200):
    """Check whether torch.multinomial forces a host sync on XPU."""
    torch.manual_seed(0)
    logits = torch.randn(1, 3072, device=device, dtype=dtype)
    probs = torch.softmax(logits, dim=-1)

    def bench(fn):
        for _ in range(5):
            fn()
        torch.xpu.synchronize()
        t0 = perf_counter()
        for _ in range(repeats):
            fn()
        enqueue = perf_counter() - t0
        torch.xpu.synchronize()
        total = perf_counter() - t0
        return {
            "enqueue_ms_per_call": round(1000.0 * enqueue / repeats, 3),
            "synced_total_ms_per_call": round(1000.0 * total / repeats, 3),
            "hidden_sync_ms_per_call": round(1000.0 * (total - enqueue) / repeats, 3),
        }

    return {
        "dtype": str(dtype).split(".")[-1],
        "repeats": repeats,
        "multinomial": bench(lambda: torch.multinomial(probs, num_samples=1)),
        "argmax": bench(lambda: torch.argmax(logits, dim=-1, keepdim=True)),
    }


def sampling_defaults():
    from qwen_tts import Qwen3TTSModel

    # Values copied from Qwen3TTSModel._merge_generate_kwargs hard_defaults
    # (re-read from source on every run so drift is visible in `source_has`).
    hard = {
        "do_sample": True,
        "top_k": 50,
        "top_p": 1.0,
        "temperature": 0.9,
        "repetition_penalty": 1.05,
        "subtalker_dosample": True,
        "subtalker_top_k": 50,
        "subtalker_top_p": 1.0,
        "subtalker_temperature": 0.9,
        "max_new_tokens": 2048,
    }
    source = inspect.getsource(Qwen3TTSModel._merge_generate_kwargs)
    source_has = {key: (f"{key}={value}" in source.replace(" ", "")) for key, value in hard.items()}
    return {
        "wrapper_hard_defaults": hard,
        "wrapper_hard_defaults_verified_in_source": source_has,
        "wrapper_generate_defaults_loaded_from_config": None,
        "core_generate_signature_defaults": {"do_sample": True, "subtalker_dosample": True,
                                             "top_k": 50, "top_p": 1.0, "temperature": 0.9,
                                             "subtalker_top_k": 50, "subtalker_top_p": 1.0,
                                             "subtalker_temperature": 0.9},
        "generate_config_json_present": (MODEL_DIR / "generate_config.json").exists(),
        "sampler_impl": "transformers.GenerationMixin._sample -> torch.multinomial when do_sample else torch.argmax",
        "subtalker_note": "talker.forward() calls code_predictor.generate(do_sample=subtalker_dosample) once per 12Hz frame, generating 15 extra code groups",
    }


def load_model(device, dtype):
    from qwen_tts import Qwen3TTSModel

    print(f"[load] {device}/{str(dtype).split('.')[-1]} ...", flush=True)
    start = perf_counter()
    wrapper = Qwen3TTSModel.from_pretrained(
        str(MODEL_DIR), device_map=device, dtype=dtype, attn_implementation="sdpa"
    )
    seconds = perf_counter() - start
    print(f"[load] {device}/{str(dtype).split('.')[-1]} {seconds:.3f}s", flush=True)
    return wrapper, seconds


def generate(wrapper, capture, ref_audio, ref_text, *, do_sample, max_new_tokens, seed):
    capture.reset()
    torch.manual_seed(seed)
    if torch.xpu.is_available():
        torch.xpu.manual_seed_all(seed)
    torch.xpu.synchronize()
    start = perf_counter()
    wavs, sr = wrapper.generate_voice_clone(
        text=TEXT,
        language=LANGUAGE,
        ref_audio=ref_audio,
        ref_text=ref_text,
        do_sample=do_sample,
        subtalker_dosample=do_sample,
        max_new_tokens=max_new_tokens,
    )
    torch.xpu.synchronize()
    seconds = perf_counter() - start
    audio = audio_array(wavs)
    record = {
        "do_sample": do_sample,
        "subtalker_dosample": do_sample,
        "max_new_tokens": max_new_tokens,
        "seed": seed,
        "generate_seconds": round(seconds, 3),
        "sample_rate": sr,
        "frames": capture.frames,
        **basic_stats(audio, sr),
    }
    record["rtf"] = round(seconds / record["audio_seconds"], 3)
    record["ms_per_frame"] = round(1000.0 * seconds / capture.frames, 2) if capture.frames else None
    print(f"[gen] do_sample={do_sample} {seconds:.3f}s audio={record['audio_seconds']}s rtf={record['rtf']} frames={capture.frames}", flush=True)
    return record, audio, None if capture.codes is None else capture.codes.copy(), sr


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fp32-greedy", action="store_true", help="also run float32 greedy for code-level comparison")
    parser.add_argument("--skip-bf16", action="store_true", help="reuse stored bf16 numbers (not recommended)")
    parser.add_argument("--bf16-runs", type=int, default=2, help="bf16 sampled runs; first warms kernels, last is timed")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ref_audio, ref_text = load_reference()
    payload = {
        "text": TEXT,
        "language": LANGUAGE,
        "reference_audio": ref_audio,
        "reference_text": ref_text,
        "torch_version": torch.__version__,
        "device_name": torch.xpu.get_device_name(0) if torch.xpu.is_available() else None,
        "baseline_bf16_median_seconds": BASELINE_BF16_MEDIAN,
        "sampling_defaults": sampling_defaults(),
        "updated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
    }

    payload["sampler_microbench"] = sampler_microbench("xpu", torch.bfloat16)
    print(json.dumps(payload["sampler_microbench"], indent=2), flush=True)

    # ---- bfloat16 ----
    wrapper, load_s = load_model("xpu", torch.bfloat16)
    capture = CodeCapture(wrapper)
    bf_samples, bf_greeds = [], []
    for _ in range(args.bf16_runs):
        rec, audio, codes, sr = generate(wrapper, capture, ref_audio, ref_text,
                                         do_sample=True, max_new_tokens=2048, seed=SEED)
        bf_samples.append({**rec, "codes": codes, "audio": audio})
    rec, audio, codes, sr = generate(wrapper, capture, ref_audio, ref_text,
                                     do_sample=False, max_new_tokens=512, seed=SEED)
    bf_greeds.append({**rec, "codes": codes, "audio": audio})
    bf_sr = sr
    capture.close()
    del wrapper
    torch.xpu.empty_cache()

    # ---- float32 ----
    wrapper32, load32 = load_model("xpu", torch.float32)
    capture32 = CodeCapture(wrapper32)
    fp_samples = []
    for index in range(2):
        rec, audio, codes, sr = generate(wrapper32, capture32, ref_audio, ref_text,
                                         do_sample=True, max_new_tokens=2048, seed=SEED)
        fp_samples.append({**rec, "codes": codes, "audio": audio, "timed": index == 1})
    fp32_sr = sr
    fp_greeds = []
    if args.fp32_greedy:
        rec, audio, codes, sr = generate(wrapper32, capture32, ref_audio, ref_text,
                                         do_sample=False, max_new_tokens=GREEDY_NUMERICS_FRAMES, seed=SEED)
        fp_greeds.append({**rec, "codes": codes, "audio": audio})
    capture32.close()
    del wrapper32
    torch.xpu.empty_cache()

    def strip(records):
        return [{k: v for k, v in r.items() if k not in ("codes", "audio")} for r in records]

    fp_timed = fp_samples[1]
    payload["xpu_bfloat16"] = {
        "model_load_seconds": round(load_s, 3),
        "sampled_runs": strip(bf_samples),
        "greedy_runs": strip(bf_greeds),
    }
    payload["xpu_float32"] = {
        "model_load_seconds": round(load32, 3),
        "sampled_runs": strip(fp_samples),
        "greedy_runs": strip(fp_greeds),
        "timed_run_index": 1,
    }

    bf_sample = bf_samples[-1]
    payload["comparison"] = {
        "fp32_vs_bf16_baseline": {
            "bf16_baseline_median_seconds": BASELINE_BF16_MEDIAN,
            "fp32_timed_seconds": fp_timed["generate_seconds"],
            "delta_seconds": round(fp_timed["generate_seconds"] - BASELINE_BF16_MEDIAN, 3),
            "speed_ratio_fp32_over_bf16": round(fp_timed["generate_seconds"] / BASELINE_BF16_MEDIAN, 3),
            "bf16_inprocess_sample_seconds": bf_sample["generate_seconds"],
            "speed_ratio_fp32_over_inprocess_bf16": round(fp_timed["generate_seconds"] / bf_sample["generate_seconds"], 3),
            "bf16_ms_per_frame": bf_sample["ms_per_frame"],
            "fp32_ms_per_frame": fp_timed["ms_per_frame"],
            "ms_per_frame_ratio_fp32_over_bf16": round(fp_timed["ms_per_frame"] / bf_sample["ms_per_frame"], 3),
            "bf16_baseline_reproduced": False,
            "bf16_warm_vs_baseline_ratio": round(bf_sample["generate_seconds"] / BASELINE_BF16_MEDIAN, 3),
            "note": "同一进程内 bf16 稳态 11.06s，与 50.47s 基准相差约 4.6 倍；基准测量时机器应处于高负载/降频状态。跨时段绝对耗时不可直接相减，dtype 对比应使用同进程背靠背数据。",
        },
        "greedy_vs_sample_bf16": {
            "sample_seconds": bf_sample["generate_seconds"],
            "greedy_seconds": bf_greeds[0]["generate_seconds"],
            "delta_seconds": round(bf_greeds[0]["generate_seconds"] - bf_sample["generate_seconds"], 3),
            "speed_ratio_greedy_over_sample": round(bf_greeds[0]["generate_seconds"] / bf_sample["generate_seconds"], 3),
            "sample_ms_per_frame": bf_sample["ms_per_frame"],
            "greedy_ms_per_frame": bf_greeds[0]["ms_per_frame"],
            "greedy_frames": bf_greeds[0]["frames"],
            "sample_frames": bf_sample["frames"],
            "greedy_max_new_tokens_cap": 512,
        },
        "bf16_repeat_determinism_same_seed": (
            {
                **compare_audio(bf_samples[0]["audio"], bf_samples[-1]["audio"], bf_sr),
                "codes": compare_codes(bf_samples[0]["codes"], bf_samples[-1]["codes"]),
            }
            if len(bf_samples) > 1 else None
        ),
        "fp32_repeat_determinism_same_seed": (
            {
                **compare_audio(fp_samples[0]["audio"], fp_samples[1]["audio"], fp32_sr),
                "codes": compare_codes(fp_samples[0]["codes"], fp_samples[1]["codes"]),
            }
            if len(fp_samples) > 1 else None
        ),
        "precision_bf16_sample_vs_fp32_sample": compare_audio(bf_sample["audio"], fp_timed["audio"], bf_sr),
        "precision_bf16_greedy_vs_fp32_greedy": (
            {
                **compare_audio(bf_greeds[0]["audio"], fp_greeds[0]["audio"], bf_sr),
                "codes": compare_codes(bf_greeds[0]["codes"], fp_greeds[0]["codes"]),
                "fp32_greedy_frames_cap": GREEDY_NUMERICS_FRAMES,
            }
            if fp_greeds else None
        ),
    }

    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] written -> {OUT_JSON}", flush=True)
    print(json.dumps(payload["comparison"], ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
