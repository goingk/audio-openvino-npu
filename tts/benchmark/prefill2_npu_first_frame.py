"""Run one native codec frame against an isolated GenAI candidate on NPU."""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-root", type=Path, required=True)
    parser.add_argument("--profile", choices=["full", "hybrid"], default="hybrid")
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--flag", choices=["0", "1"], required=True)
    parser.add_argument("--max-new-tokens", type=int, default=2)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.max_new_tokens < 2:
        parser.error("max-new-tokens must be at least 2 to emit one native frame")
    if args.out.exists():
        parser.error(f"output already exists: {args.out}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    perf_path = args.out.with_suffix(".perf.json").resolve()
    if perf_path.exists():
        parser.error(f"perf output already exists: {perf_path}")

    os.environ["OV_GENAI_QWEN_TTS_PREDICTOR_PREFILL2"] = args.flag
    os.environ["OV_GENAI_QWEN_TTS_PERF"] = "1"
    os.environ["OV_GENAI_QWEN_TTS_PERF_JSON"] = str(perf_path)

    import numpy as np

    import synthesize_ov as sov

    sov.setup_local_genai()
    runtime_root = args.runtime_root.resolve()
    sys.path.insert(0, str(runtime_root))
    import openvino_genai as genai

    module_file = Path(genai.__file__).resolve()
    expected_package = runtime_root / "openvino_genai"
    if expected_package not in module_file.parents:
        raise RuntimeError(f"loaded wrong openvino_genai: {module_file}")

    _, profile = sov.load_profile(args.profile)
    started = time.perf_counter()
    pipe = genai.Text2SpeechPipeline(
        str(sov.MODEL_DIR),
        "NPU",
        **sov.build_pipeline_properties(profile, args.cache_dir.resolve()),
    )
    construct_seconds = time.perf_counter() - started

    reference, ref_text = sov.load_reference()
    started = time.perf_counter()
    speaker, ref_codec = pipe.prepare_reference(reference)
    reference_seconds = time.perf_counter() - started

    cfg = pipe.get_generation_config()
    cfg.language = "Chinese"
    cfg.ref_text = ref_text
    cfg.ref_codec_ids = ref_codec
    cfg.rng_seed = 1234
    cfg.max_new_tokens = args.max_new_tokens
    frames = []

    def callback(chunk) -> bool:
        frames.append(np.array(chunk.data, copy=True))
        return True

    text = "今天天气真不错。"
    started = time.perf_counter()
    result = pipe.generate_codec_stream(text, speaker, cfg, callback, 4)
    generation_seconds = time.perf_counter() - started
    if not frames:
        raise RuntimeError("native codec stream returned no frame")
    codes = np.concatenate(frames, axis=0).astype(np.int64, copy=False)
    if codes.ndim != 2 or codes.shape[1] != 16:
        raise RuntimeError(f"unexpected first-frame codes shape: {codes.shape}")

    perf = json.loads(perf_path.read_text(encoding="utf-8"))
    predictor_stage = perf.get("stages", {}).get("code_predictor_model")
    loaded_binaries = sov.loaded_binaries()
    candidate_dll = str((expected_package / "openvino_genai.dll").resolve())
    report = {
        "kind": "prefill2_npu_first_frame",
        "status": "ok",
        "feature_flag": args.flag,
        "profile": args.profile,
        "genai_module": str(module_file),
        "genai_version": genai.get_version(),
        "candidate_dll": candidate_dll,
        "candidate_dll_sha256": loaded_binaries.get(candidate_dll.replace("\\", "/")),
        "cache_dir": str(args.cache_dir.resolve()),
        "construct_seconds": construct_seconds,
        "reference_seconds": reference_seconds,
        "generation_seconds": generation_seconds,
        "text": text,
        "seed": 1234,
        "max_new_tokens": args.max_new_tokens,
        "callback_count": len(frames),
        "generated_frames": result.generated_frames,
        "stop_reason": result.stop_reason,
        "codes_shape": list(codes.shape),
        "codes_sha256": hashlib.sha256(codes.tobytes()).hexdigest(),
        "first_frame_codes": codes[0].tolist(),
        "predictor_stage": predictor_stage,
        "perf": perf,
    }
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
