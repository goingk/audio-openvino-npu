# -*- coding: utf-8 -*-
"""Per-token decode microbenchmark for Qwen3-TTS-12Hz-0.6B-Base.

Instruments (runtime monkeypatch only, site-packages untouched):
  * talker.forward              -> one call per generated token (plus prefill)
  * talker.code_predictor.forward -> 1 prefill + 15 decode calls per token
  * talker.generate             -> whole autoregressive loop
  * Qwen3TTSForConditionalGeneration.generate -> AR core of voice clone
  * speech_tokenizer.decode     -> codec vocoder stage

For XPU each instrumented call is surrounded by torch.xpu.synchronize(), which
records true device latency; the enqueue-only wall time is recorded in the same
run as the unsynchronized contrast. CPU runs float32 with the same wrappers
(synchronize is a no-op there).
"""
import argparse
import functools
import gc
import json
import os
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
MODEL_DIR = ROOT / "models" / "Qwen3-TTS-12Hz-0.6B-Base"
REF_AUDIO = ROOT / "Voice Repository" / "八重神子.wav"
REF_TEXT = "哎呀，小家伙，你对我的口味了解得很清楚吗？"
TEXT = "今天天气真不错，我们下午一起去公园散步吧。"
LANGUAGE = "Chinese"
OUT_JSON = HERE / "micro_decode_result.json"


def quantile(values, q):
    s = sorted(values)
    if not s:
        return float("nan")
    if len(s) == 1:
        return s[0]
    pos = (len(s) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def stats_s(values):
    if not values:
        return {"n": 0}
    med = statistics.median(values)
    return {
        "n": len(values),
        "median_s": med,
        "median_ms": med * 1e3,
        "mean_s": statistics.fmean(values),
        "min_s": min(values),
        "max_s": max(values),
        "p95_s": quantile(values, 0.95),
        "p95_ms": quantile(values, 0.95) * 1e3,
        "sum_s": sum(values),
        "stdev_s": statistics.stdev(values) if len(values) > 1 else 0.0,
    }


class Recorder:
    def __init__(self, device_type, verbose=True):
        self.device_type = device_type
        self.verbose = verbose
        self.talker = []
        self.cp = []
        self.core_generate = None
        self.talker_generate = None
        self.tokenizer_decode = None
        self.current_talker = -1
        self._patched = []

    def _time(self, fn):
        if self.device_type == "xpu":
            torch.xpu.synchronize()
        t0 = time.perf_counter()
        out = fn()
        enqueue = time.perf_counter() - t0
        if self.device_type == "xpu":
            torch.xpu.synchronize()
        synced = time.perf_counter() - t0
        return out, synced, enqueue

    def _patch(self, module, name, wrapper):
        had_instance_attr = name in module.__dict__
        original = getattr(module, name)
        self._patched.append((module, name, original, had_instance_attr))
        setattr(module, name, wrapper)
        return original

    def install(self, core):
        talker = core.talker
        cp = talker.code_predictor
        orig_talker_forward = talker.forward
        orig_cp_forward = cp.forward
        orig_talker_generate = talker.generate
        orig_core_generate = core.generate
        orig_decode = core.speech_tokenizer.decode

        @functools.wraps(orig_talker_forward)
        def talker_forward(*args, **kwargs):
            ie = kwargs.get("inputs_embeds")
            kind = "prefill" if (ie is not None and ie.shape[1] > 1) else "decode"
            idx = len(self.talker)
            self.current_talker = idx
            cp_start = len(self.cp)

            def call():
                return orig_talker_forward(*args, **kwargs)

            out, synced, enqueue = self._time(call)
            n_positions = int(ie.shape[1]) if ie is not None else 1
            self.talker.append(
                {
                    "index": idx,
                    "kind": kind,
                    "positions": n_positions,
                    "synced_s": synced,
                    "enqueue_s": enqueue,
                    "cp_start": cp_start,
                    "cp_end": len(self.cp),
                }
            )
            if self.verbose and kind == "decode" and len(self.talker) % 10 == 0:
                print(
                    f"  [{self.device_type}] token {len(self.talker)}: "
                    f"talker {synced * 1e3:.1f} ms (enqueue {enqueue * 1e3:.1f} ms)",
                    flush=True,
                )
            return out

        @functools.wraps(orig_cp_forward)
        def cp_forward(*args, **kwargs):
            ie = kwargs.get("inputs_embeds")
            kind = "prefill" if (ie is not None and ie.shape[1] > 1) else "decode"
            n_positions = int(ie.shape[1]) if ie is not None else 1

            def call():
                return orig_cp_forward(*args, **kwargs)

            out, synced, enqueue = self._time(call)
            self.cp.append(
                {
                    "talker_index": self.current_talker,
                    "kind": kind,
                    "positions": n_positions,
                    "synced_s": synced,
                    "enqueue_s": enqueue,
                }
            )
            return out

        @functools.wraps(orig_talker_generate)
        def talker_generate(*args, **kwargs):
            out, synced, enqueue = self._time(lambda: orig_talker_generate(*args, **kwargs))
            self.talker_generate = {"synced_s": synced, "enqueue_s": enqueue}
            return out

        @functools.wraps(orig_core_generate)
        def core_generate(*args, **kwargs):
            out, synced, enqueue = self._time(lambda: orig_core_generate(*args, **kwargs))
            frames = None
            if isinstance(out, (tuple, list)) and out and isinstance(out[0], list):
                try:
                    frames = [int(x.shape[0]) for x in out[0]]
                except Exception:
                    frames = None
            self.core_generate = {"synced_s": synced, "enqueue_s": enqueue, "code_frames": frames}
            return out

        @functools.wraps(orig_decode)
        def tokenizer_decode(*args, **kwargs):
            out, synced, enqueue = self._time(lambda: orig_decode(*args, **kwargs))
            self.tokenizer_decode = {"synced_s": synced, "enqueue_s": enqueue}
            return out

        self._patch(talker, "forward", talker_forward)
        self._patch(cp, "forward", cp_forward)
        self._patch(talker, "generate", talker_generate)
        self._patch(core, "generate", core_generate)
        self._patch(core.speech_tokenizer, "decode", tokenizer_decode)

    def uninstall(self):
        for module, name, original, had_instance_attr in reversed(self._patched):
            if had_instance_attr:
                setattr(module, name, original)
            else:
                try:
                    delattr(module, name)
                except AttributeError:
                    pass
        self._patched.clear()


def load_model(device, dtype):
    from qwen_tts import Qwen3TTSModel

    t0 = time.perf_counter()
    model = Qwen3TTSModel.from_pretrained(
        str(MODEL_DIR),
        device_map=device,
        dtype=dtype,
        attn_implementation="sdpa",
        local_files_only=True,
    )
    return model, time.perf_counter() - t0


def summarize(rec, total_s, audio_s, sr, max_new_tokens):
    talker_all = rec.talker
    talker_pre = [x for x in talker_all if x["kind"] == "prefill"]
    talker_dec = [x for x in talker_all if x["kind"] == "decode"]
    cp_all = rec.cp
    cp_pre = [x for x in cp_all if x["kind"] == "prefill"]
    cp_dec = [x for x in cp_all if x["kind"] == "decode"]

    cp_by_token = {}
    for c in cp_all:
        cp_by_token.setdefault(c["talker_index"], []).append(c)

    steps = []
    for t in talker_dec:
        cps = cp_by_token.get(t["index"], [])
        cp_sum = sum(c["synced_s"] for c in cps)
        cp_enq = sum(c["enqueue_s"] for c in cps)
        steps.append(
            {
                "token": len(steps),
                "talker_synced_ms": t["synced_s"] * 1e3,
                "talker_enqueue_ms": t["enqueue_s"] * 1e3,
                "talker_self_ms": (t["synced_s"] - cp_sum) * 1e3,
                "cp_calls": len(cps),
                "cp_synced_ms": cp_sum * 1e3,
                "cp_enqueue_ms": cp_enq * 1e3,
            }
        )

    token_total = [t["synced_s"] for t in talker_dec]
    token_enqueue = [t["enqueue_s"] for t in talker_dec]
    token_cp = [s["cp_synced_ms"] / 1e3 for s in steps]
    token_self = [s["talker_self_ms"] / 1e3 for s in steps]
    cp_calls_per_token = [s["cp_calls"] for s in steps]

    talker_sum = sum(token_total)
    cp_sum = sum(x["synced_s"] for x in cp_all)
    core_s = rec.core_generate["synced_s"] if rec.core_generate else None
    decode_s = rec.tokenizer_decode["synced_s"] if rec.tokenizer_decode else None
    core_enq = rec.core_generate["enqueue_s"] if rec.core_generate else None
    decode_enq = rec.tokenizer_decode["enqueue_s"] if rec.tokenizer_decode else None
    frames = rec.core_generate.get("code_frames") if rec.core_generate else None

    return {
        "total_generate_s": total_s,
        "audio_s": audio_s,
        "sample_rate": sr,
        "rtf": total_s / audio_s if audio_s else None,
        "max_new_tokens": max_new_tokens,
        "talker_calls": len(talker_all),
        "talker_prefill_calls": len(talker_pre),
        "token_steps": len(talker_dec),
        "token_steps_hit_cap": len(talker_dec) >= max_new_tokens,
        "code_frames": frames,
        "code_frames_total": sum(frames) if frames else None,
        "codec_hz": 12.5,
        "talker": {
            "prefill": stats_s([x["synced_s"] for x in talker_pre]),
            "decode_synced": stats_s(token_total),
            "decode_enqueue": stats_s(token_enqueue),
            "decode_self": stats_s(token_self),
            "prefill_positions": [x["positions"] for x in talker_pre],
        },
        "talker_generate": rec.talker_generate,
        "code_predictor": {
            "calls": len(cp_all),
            "calls_per_token": stats_s([float(x) for x in cp_calls_per_token]),
            "prefill": stats_s([x["synced_s"] for x in cp_pre]),
            "prefill_positions": [x["positions"] for x in cp_pre],
            "decode": stats_s([x["synced_s"] for x in cp_dec]),
            "decode_enqueue": stats_s([x["enqueue_s"] for x in cp_dec]),
            "all_synced": stats_s([x["synced_s"] for x in cp_all]),
            "per_token_sum": stats_s(token_cp),
        },
        "core_generate_s": core_s,
        "core_generate_enqueue_s": core_enq,
        "tokenizer_decode_s": decode_s,
        "tokenizer_decode_enqueue_s": decode_enq,
        "shares": {
            "talker_sum_s": talker_sum,
            "cp_sum_s": cp_sum,
            "talker_self_sum_s": max(talker_sum - cp_sum, 0.0),
            "cp_of_talker": cp_sum / talker_sum if talker_sum else None,
            "cp_of_core": cp_sum / core_s if core_s else None,
            "talker_of_core": talker_sum / core_s if core_s else None,
            "core_of_total": core_s / total_s if core_s else None,
            "tokenizer_of_total": decode_s / total_s if decode_s else None,
            "ar_plus_decode_gap_s": (total_s - (core_s or 0) - (decode_s or 0)),
        },
        "steps": steps,
    }


def run_device(device, dtype_name, max_new_tokens):
    dtype = getattr(torch, dtype_name)
    print(f"\n=== {device} / {dtype_name} ===", flush=True)
    result = {"device": device, "dtype": dtype_name, "status": "ok"}
    model = None
    rec = None
    try:
        model, load_s = load_model(device, dtype)
        result["model_load_s"] = load_s
        print(f"loaded in {load_s:.2f} s", flush=True)

        t0 = time.perf_counter()
        prompt = model.create_voice_clone_prompt(
            ref_audio=str(REF_AUDIO),
            ref_text=REF_TEXT,
            x_vector_only_mode=False,
        )
        result["prompt_build_s"] = time.perf_counter() - t0
        print(f"prompt built in {result['prompt_build_s']:.2f} s", flush=True)

        rec = Recorder(device)
        rec.install(model.model)
        if device == "xpu":
            torch.xpu.synchronize()
        t0 = time.perf_counter()
        wavs, sr = model.generate_voice_clone(
            text=TEXT,
            language=LANGUAGE,
            voice_clone_prompt=prompt,
            max_new_tokens=max_new_tokens,
        )
        total_s = time.perf_counter() - t0
        rec.uninstall()

        audio = np.asarray(wavs[0], dtype=np.float32)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        audio_s = len(audio) / sr
        result.update(summarize(rec, total_s, audio_s, sr, max_new_tokens))
        result["audio_finite"] = bool(np.isfinite(audio).all())

        print(
            f"done: tokens={result['token_steps']} audio={audio_s:.2f}s "
            f"total={total_s:.2f}s core={result['core_generate_s']:.2f}s "
            f"decode={result['tokenizer_decode_s']:.2f}s",
            flush=True,
        )
        print(
            f"  talker median={result['talker']['decode_synced']['median_ms']:.1f} ms | "
            f"cp per-token={result['code_predictor']['per_token_sum']['median_ms']:.1f} ms | "
            f"cp share of talker={result['shares']['cp_of_talker']:.1%}",
            flush=True,
        )
        if result["talker_generate"]:
            print(
                f"  talker.generate={result['talker_generate']['synced_s']:.2f}s "
                f"(enqueue {result['talker_generate']['enqueue_s']:.2f}s)",
                flush=True,
            )
    except Exception as exc:  # noqa: BLE001 - one device failing must not hide the other
        result["status"] = "error"
        result["error"] = f"{type(exc).__name__}: {exc}"
        print(f"ERROR on {device}: {result['error']}", file=sys.stderr, flush=True)
    finally:
        if rec is not None:
            try:
                rec.uninstall()
            except Exception:
                pass
        if model is not None:
            del model
        gc.collect()
        if device == "xpu":
            try:
                torch.xpu.empty_cache()
            except Exception:
                pass
    return result


def raw_perf_reference():
    path = HERE / "raw_perf_result.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None

    def find(rows, n, dtype, device):
        for r in rows:
            if r.get("n") == n and r.get("dtype") == dtype and r.get("device") == device:
                return r
        return None

    out = {"matmul": {}, "small_matmul": {}, "sync_floor": data.get("sync_floor")}
    for n in (2048, 4096):
        for dtype in ("bfloat16", "float32"):
            key = f"n{n}_{dtype}"
            out["matmul"][key] = {
                d: (find(data.get("matmul", []), n, dtype, d) or {}).get("tflops_median")
                for d in ("xpu", "cpu")
            }
    for n in (128, 512):
        for dtype in ("bfloat16", "float32"):
            key = f"n{n}_{dtype}"
            out["small_matmul"][key] = {
                d: (find(data.get("small_matmul", []), n, dtype, d) or {}).get("median_us")
                for d in ("xpu", "cpu")
            }
    return out


def compare(runs):
    by_dev = {r["device"]: r for r in runs if r.get("status") == "ok"}
    if "xpu" not in by_dev or "cpu" not in by_dev:
        return None
    x, c = by_dev["xpu"], by_dev["cpu"]

    def ratio(a, b):
        if a is None or b in (None, 0):
            return None
        return a / b

    return {
        "token_steps": {"xpu": x["token_steps"], "cpu": c["token_steps"]},
        "talker_median_ms": {
            "xpu": x["talker"]["decode_synced"]["median_ms"],
            "cpu": c["talker"]["decode_synced"]["median_ms"],
        },
        "talker_median_ratio_xpu_over_cpu": ratio(
            x["talker"]["decode_synced"]["median_ms"],
            c["talker"]["decode_synced"]["median_ms"],
        ),
        "cp_per_token_median_ms": {
            "xpu": x["code_predictor"]["per_token_sum"]["median_ms"],
            "cpu": c["code_predictor"]["per_token_sum"]["median_ms"],
        },
        "cp_per_token_ratio_xpu_over_cpu": ratio(
            x["code_predictor"]["per_token_sum"]["median_ms"],
            c["code_predictor"]["per_token_sum"]["median_ms"],
        ),
        "total_s": {"xpu": x["total_generate_s"], "cpu": c["total_generate_s"]},
        "total_ratio_xpu_over_cpu": ratio(x["total_generate_s"], c["total_generate_s"]),
        "core_s": {"xpu": x["core_generate_s"], "cpu": c["core_generate_s"]},
        "core_ratio_xpu_over_cpu": ratio(x["core_generate_s"], c["core_generate_s"]),
        "tokenizer_decode_s": {
            "xpu": x["tokenizer_decode_s"],
            "cpu": c["tokenizer_decode_s"],
        },
        "tokenizer_decode_ratio_xpu_over_cpu": ratio(
            x["tokenizer_decode_s"], c["tokenizer_decode_s"]
        ),
    }


def main():
    parser = argparse.ArgumentParser(description="Qwen3-TTS per-token decode diagnostics")
    parser.add_argument("--device", choices=["both", "xpu", "cpu"], default="both")
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--out", default=str(OUT_JSON))
    args = parser.parse_args()

    torch.manual_seed(0)
    print(f"torch {torch.__version__} | xpu available={torch.xpu.is_available()}", flush=True)
    print(f"text: {TEXT}", flush=True)
    print(f"ref:  {REF_AUDIO}", flush=True)

    plan = []
    if args.device in ("both", "xpu"):
        plan.append(("xpu", "bfloat16"))
    if args.device in ("both", "cpu"):
        plan.append(("cpu", "float32"))

    runs = []
    t_start = time.perf_counter()
    for device, dtype_name in plan:
        runs.append(run_device(device, dtype_name, args.max_new_tokens))

    result = {
        "meta": {
            "timestamp": datetime.now().astimezone().isoformat(),
            "torch": torch.__version__,
            "python": sys.version,
            "model": str(MODEL_DIR),
            "text": TEXT,
            "language": LANGUAGE,
            "ref_audio": str(REF_AUDIO),
            "ref_text": REF_TEXT,
            "max_new_tokens": args.max_new_tokens,
            "cpu_threads": torch.get_num_threads(),
            "warmup": "none beyond model load; first steps include any one-time kernel setup",
            "timing": "per-forward xpu sync before/after (synced) and enqueue-only wall (enqueue)",
            "elapsed_s": time.perf_counter() - t_start,
        },
        "runs": runs,
        "comparison": compare(runs),
        "raw_perf_reference": raw_perf_reference(),
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\nwrote {args.out}", flush=True)
    if result["comparison"]:
        cmp = result["comparison"]
        print(
            f"XPU/CPU ratio: talker/token {cmp['talker_median_ratio_xpu_over_cpu']:.2f}x | "
            f"core {cmp['core_ratio_xpu_over_cpu']:.2f}x | "
            f"vocoder {cmp['tokenizer_decode_ratio_xpu_over_cpu']:.2f}x | "
            f"total {cmp['total_ratio_xpu_over_cpu']:.2f}x",
            flush=True,
        )


if __name__ == "__main__":
    main()
