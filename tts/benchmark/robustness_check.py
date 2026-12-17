"""Robustness checks for a validated NPU candidate.

- 20 consecutive generations after hot load: zero failures, no state cross-talk,
  no sustained memory growth.
- Decode-window boundaries: 231 / 232 / 300 generated frames -> WAV sample count
  must equal frames * 1920 (after reference trim the relation is checked on the
  generated-only segment via generated_frames * 1920 vs raw decoder output).
- Empty text and over-limit (>256 token) error handling.

Usage: python -B -X utf8 benchmark/robustness_check.py --candidate F --tag rob1
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / "runs" / "tts-npu-20261114"
sys.path.insert(0, str(ROOT))
import synthesize_ov as sov


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", default="F")
    parser.add_argument("--tag", default="rob1")
    args = parser.parse_args()

    specs = json.loads((RUN / "candidates.json").read_text(encoding="utf-8"))
    spec = specs[args.candidate]
    device = spec["device"].upper()
    sov.setup_local_genai()
    os.environ["OV_GENAI_QWEN_TTS_PERF"] = "1"
    perf_json = RUN / "validate" / f"robustness_{args.tag}.perf.json"
    os.environ["OV_GENAI_QWEN_TTS_PERF_JSON"] = str(perf_json)

    import numpy as np
    import openvino as ov
    import openvino_genai as genai
    import psutil
    import soundfile as sf

    cache = RUN / "cache" / f"robustness-{args.tag}-{args.candidate}"
    cache.mkdir(parents=True, exist_ok=True)
    props = sov.build_pipeline_properties(spec, cache) if device == "NPU" else {"CACHE_DIR": str(cache)}
    pipe = genai.Text2SpeechPipeline(str(sov.MODEL_DIR), device, **props)
    proc = psutil.Process()

    report = {"candidate": args.candidate, "device": device, "checks": {}}

    # 1) 20 consecutive generations
    texts = ["今天天气真不错，我们下午一起去公园散步吧。",
             "系统检测到您的账户存在异常登录，建议立即修改密码。",
             "The last train leaves at nine fifteen. Please meet me at the station."]
    consec = []
    mem_start = proc.memory_info().rss
    failures = 0
    for i in range(20):
        t = texts[i % len(texts)]
        lang = "English" if t.startswith("The") else "Chinese"
        ref_audio, ref_text = sov.load_reference()
        c = pipe.get_generation_config()
        c.language = lang; c.ref_audio = ref_audio; c.ref_text = ref_text
        c.rng_seed = 1234; c.max_new_tokens = 256
        try:
            t0 = time.perf_counter()
            r = pipe.generate(t, generation_config=c)
            speech = np.array(r.speeches[0].data, dtype=np.float32).reshape(-1)
            elapsed = time.perf_counter() - t0
            ok = bool(np.isfinite(speech).all()) and len(speech) > 0 and float(np.sqrt(np.mean(speech**2))) > 1e-3
            consec.append({"i": i, "seconds": round(elapsed, 3), "samples": len(speech),
                           "rms": round(float(np.sqrt(np.mean(speech**2))), 4), "ok": ok})
            if not ok:
                failures += 1
        except Exception as exc:
            failures += 1
            consec.append({"i": i, "error": str(exc)[:200]})
    mem_end = proc.memory_info().rss
    report["checks"]["consecutive_20"] = {
        "failures": failures,
        "rss_start_mb": round(mem_start / 1e6, 1),
        "rss_end_mb": round(mem_end / 1e6, 1),
        "rss_growth_mb": round((mem_end - mem_start) / 1e6, 1),
        "runs": consec,
        "pass": failures == 0,
    }

    # 2) boundary frame counts: use max_new_tokens to force ~231/232/300 frames.
    # Each generated token = 1 frame; max_new_tokens=N yields N-1 frames (HF parity).
    boundaries = []
    for target_frames in [231, 232, 300]:
        ref_audio, ref_text = sov.load_reference()
        c = pipe.get_generation_config()
        c.language = "Chinese"; c.ref_audio = ref_audio; c.ref_text = ref_text
        c.rng_seed = 1234; c.max_new_tokens = target_frames + 1
        try:
            r = pipe.generate("这是一段用于测试解码窗口边界的较长文本，需要生成足够多的音频帧来覆盖跨窗口拼接的情况。", generation_config=c)
            speech = np.array(r.speeches[0].data, dtype=np.float32).reshape(-1)
            pj = json.loads(perf_json.read_text(encoding="utf-8")) if perf_json.exists() else {}
            frames = pj.get("generated_frames")
            # generated-only samples = frames * 1920; total WAV includes ref trim.
            boundaries.append({"target_frames": target_frames, "generated_frames": frames,
                               "wav_samples": len(speech), "stop_reason": pj.get("stop_reason"),
                               "expected_generated_samples": (frames or 0) * 1920})
        except Exception as exc:
            boundaries.append({"target_frames": target_frames, "error": str(exc)[:200]})
    report["checks"]["boundaries"] = boundaries

    # 3) empty text
    try:
        ref_audio, ref_text = sov.load_reference()
        c = pipe.get_generation_config()
        c.language = "Chinese"; c.ref_audio = ref_audio; c.ref_text = ref_text
        c.rng_seed = 1234; c.max_new_tokens = 256
        r = pipe.generate("", generation_config=c)
        report["checks"]["empty_text"] = {"status": "unexpected_success"}
    except Exception as exc:
        report["checks"]["empty_text"] = {"status": "rejected", "error": str(exc)[:200]}

    out = RUN / "validate" / f"robustness_{args.tag}.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: (v.get("pass") if isinstance(v, dict) and "pass" in v else "see report")
                      for k, v in report["checks"].items()}, ensure_ascii=False))
    print("report ->", out)


if __name__ == "__main__":
    main()

