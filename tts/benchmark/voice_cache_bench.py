"""Measure a resident ICL voice cache in isolated, reproducible processes."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import synthesize_ov as sov

TEXT = "今天天气真不错，我们下午一起去公园散步吧。"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=["full", "hybrid"], required=True)
    parser.add_argument("--mode", choices=["cached", "direct"], required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--runtime-root", type=Path, default=None,
                        help="parent of an experimental openvino_genai package")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--text", default=TEXT)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--timed", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    if args.warmup < 0 or args.timed < 1:
        parser.error("warmup must be >=0 and timed must be >=1")
    if args.out.exists():
        parser.error("output already exists")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    perf_path = args.out.with_suffix(".perf.json").resolve()
    os.environ["OV_GENAI_QWEN_TTS_PERF"] = "1"
    os.environ["OV_GENAI_QWEN_TTS_PERF_JSON"] = str(perf_path)
    sov.setup_local_genai()
    if args.runtime_root is not None:
        sys.path.insert(0, str(args.runtime_root.resolve()))
    import numpy as np
    import openvino as ov
    import openvino_genai as genai

    _, spec = sov.load_profile(args.profile)
    cache_empty = not any(args.cache_dir.iterdir())
    start = time.perf_counter()
    pipe = genai.Text2SpeechPipeline(str(sov.MODEL_DIR), "NPU", **sov.build_pipeline_properties(spec, args.cache_dir.resolve()))
    load_time = time.perf_counter() - start
    reference, ref_text = sov.load_reference()
    cfg = pipe.get_generation_config()
    cfg.language, cfg.ref_audio, cfg.ref_text = "Chinese", reference, ref_text
    cfg.rng_seed, cfg.max_new_tokens = args.seed, 256
    start = time.perf_counter()
    prep = pipe.generate(args.text, generation_config=cfg)
    prep_time = time.perf_counter() - start
    embedding = ov.Tensor(np.array(prep.speaker_embedding.data, copy=True))
    ref_codes = ov.Tensor(np.array(prep.ref_codec_ids.data, copy=True))
    if not embedding.get_size() or not ref_codes.get_size():
        raise RuntimeError("reference extraction returned empty tensors")
    preparation_hash = hashlib.sha256(np.asarray(prep.speeches[0].data).tobytes()).hexdigest()

    records = []
    for idx in range(args.warmup + args.timed):
        start = time.perf_counter()
        cfg = pipe.get_generation_config()
        cfg.language, cfg.ref_text = "Chinese", ref_text
        cfg.rng_seed, cfg.max_new_tokens = args.seed, 256
        if args.mode == "cached":
            cfg.ref_codec_ids = ref_codes
            result = pipe.generate(args.text, speaker_embedding=embedding, generation_config=cfg)
        else:
            cfg.ref_audio, cfg.ref_text = sov.load_reference()
            result = pipe.generate(args.text, generation_config=cfg)
        pcm = np.array(result.speeches[0].data, dtype=np.float32).reshape(-1)
        elapsed = time.perf_counter() - start
        perf = json.loads(perf_path.read_text(encoding="utf-8"))
        if perf.get("stop_reason") != "eos" or not np.isfinite(pcm).all() or pcm.size != perf.get("generated_frames", -1) * 1920:
            raise RuntimeError(f"invalid result: stop={perf.get('stop_reason')} samples={pcm.size} frames={perf.get('generated_frames')}")
        record = {"index": idx, "kind": "warmup" if idx < args.warmup else "timed",
                  "seconds": elapsed, "audio_seconds": pcm.size / 24000,
                  "rtf": elapsed / (pcm.size / 24000), "samples": int(pcm.size),
                  "generated_frames": perf["generated_frames"], "stop_reason": perf["stop_reason"],
                  "pcm_sha256": hashlib.sha256(pcm.tobytes()).hexdigest(), "stages": perf.get("stages", {})}
        records.append(record)
        print(f"[{args.profile}/{args.mode}] {record['kind']} {idx}: {elapsed:.3f}s", flush=True)
    timed = [r for r in records if r["kind"] == "timed"]
    result = {"kind": "resident_voice_cache_benchmark", "status": "ok",
              "profile": args.profile, "mode": args.mode, "text": args.text,
              "seed": args.seed, "model": str(sov.MODEL_DIR), "devices": spec["devices"],
              "cache_dir": str(args.cache_dir.resolve()), "load_kind": "cold" if cache_empty else "hot",
              "model_load_seconds": load_time, "reference_prepare_seconds": prep_time,
              "reference_prepare_includes_one_full_generation": True,
              "predictor_prefill2": os.environ.get("OV_GENAI_QWEN_TTS_PREDICTOR_PREFILL2", "0"),
              "reference_pcm_sha256": preparation_hash,
              "genai_module": genai.__file__, "genai_version": genai.get_version(),
              "python": sys.executable, "warmup": args.warmup, "timed": args.timed,
              "p50_seconds": float(np.percentile([r['seconds'] for r in timed], 50)),
              "p95_seconds": float(np.percentile([r['seconds'] for r in timed], 95)),
              "p50_rtf": float(np.percentile([r['rtf'] for r in timed], 50)),
              "all_pcm_equal_prepare": all(r['pcm_sha256'] == preparation_hash for r in records),
              "samples": records}
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(str(args.out), flush=True)


if __name__ == "__main__":
    main()
