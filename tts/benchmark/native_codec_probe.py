"""Compare native incremental codec frames with the existing complete request."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import synthesize_ov as sov


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-root", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sov.setup_local_genai()
    sys.path.insert(0, str(args.runtime_root.resolve()))
    import openvino as ov
    import openvino_genai as genai
    if not hasattr(genai.Text2SpeechPipeline, "generate_codec_stream"):
        raise RuntimeError(f"loaded GenAI has no native codec stream: {genai.__file__}")
    _, profile = sov.load_profile("hybrid")
    pipe = genai.Text2SpeechPipeline(str(sov.MODEL_DIR), "NPU", **sov.build_pipeline_properties(profile, args.cache_dir))
    ref, ref_text = sov.load_reference()
    speaker, ref_codec = pipe.prepare_reference(ref)
    cfg = pipe.get_generation_config()
    cfg.language, cfg.ref_text, cfg.ref_codec_ids = "Chinese", ref_text, ref_codec
    cfg.rng_seed, cfg.max_new_tokens = 1234, 256
    text = "今天天气真不错，我们下午一起去公园散步吧。"
    codes, callback_times = [], []
    start = time.perf_counter()
    def callback(frames):
        callback_times.append(time.perf_counter() - start)
        codes.append(np.array(frames.data, copy=True))
        return True
    res = pipe.generate_codec_stream(text, speaker, cfg, callback, 4)
    native_seconds = time.perf_counter() - start
    generated = np.concatenate(codes, axis=0)
    if generated.shape != (res.generated_frames, 16) or res.stop_reason != "eos":
        raise RuntimeError(f"unexpected native result {generated.shape}, {res.stop_reason}, {res.generated_frames}")
    batch = pipe.generate(text, speaker_embedding=speaker, generation_config=cfg)
    batch_pcm = np.asarray(batch.speeches[0].data, np.float32).reshape(-1).copy()
    ref_codes = np.asarray(ref_codec.data, np.int64).reshape(-1, 16)
    all_codes = np.concatenate((ref_codes, generated), axis=0)
    if len(all_codes) > 231:
        raise RuntimeError("probe sentence must fit in the 231-frame reference decoder window")
    packed = np.zeros((1, 16, 256), np.int64)
    packed[0, :, :len(all_codes)] = all_codes.T
    core = ov.Core()
    model = core.read_model(sov.MODEL_DIR / "openvino_codec_decoder.xml")
    model.reshape({"audio_codes": [1, 16, 256]})
    req = core.compile_model(model, "GPU", {"CACHE_DIR": str(args.cache_dir)}).create_infer_request()
    raw = np.asarray(req.infer({"audio_codes": ov.Tensor(packed)})["waveform"]).reshape(-1)
    from_native = raw[len(ref_codes) * 1920:len(all_codes) * 1920].copy()
    if from_native.shape != batch_pcm.shape:
        raise RuntimeError(f"native PCM shape mismatch: {from_native.shape} vs {batch_pcm.shape}")
    difference = np.abs(batch_pcm - from_native)
    stop_batches = []
    def cancel(frames):
        stop_batches.append(np.array(frames.data, copy=True))
        return False
    cancelled = pipe.generate_codec_stream(text, speaker, cfg, cancel, 4)
    recovered = []
    def again(frames):
        recovered.append(np.array(frames.data, copy=True))
        return True
    replay = pipe.generate_codec_stream(text, speaker, cfg, again, 4)
    recovered_codes = np.concatenate(recovered, axis=0)
    cap_cfg = pipe.get_generation_config()
    cap_cfg.language, cap_cfg.ref_text, cap_cfg.ref_codec_ids = "Chinese", ref_text, ref_codec
    cap_cfg.rng_seed, cap_cfg.max_new_tokens = 1234, 10
    cap_batches = []
    def cap_cb(frames):
        cap_batches.append(np.array(frames.data, copy=True))
        return True
    capped = pipe.generate_codec_stream(text, speaker, cap_cfg, cap_cb, 4)
    report = {"kind": "native_codec_stream_probe", "genai_module": genai.__file__,
              "profile": "hybrid", "text": text, "seed": 1234, "reference_frames": len(ref_codes),
              "generated_frames": res.generated_frames, "stop_reason": res.stop_reason,
              "native_seconds": native_seconds, "callback_times_seconds": callback_times,
              "callback_batch_frames": [len(c) for c in codes], "batch_pcm_samples": len(batch_pcm),
              "native_decode_samples": len(from_native),
              "batch_vs_native_pcm_equal": bool(np.array_equal(batch_pcm, from_native)),
              "batch_vs_native_max_abs_diff": float(difference.max()) if difference.size else 0,
              "batch_sha256": hashlib.sha256(batch_pcm.tobytes()).hexdigest(),
              "native_sha256": hashlib.sha256(from_native.tobytes()).hexdigest(),
              "cancel_stop": cancelled.stop_reason, "cancel_callback_count": len(stop_batches),
              "cancel_generated_frames": cancelled.generated_frames,
              "recovery_stop": replay.stop_reason,
              "recovery_codes_equal": bool(np.array_equal(generated, recovered_codes)),
              "cap_stop": capped.stop_reason, "cap_generated_frames": capped.generated_frames,
              "cap_callback_frames": [len(x) for x in cap_batches]}
    np.savez_compressed(args.out.with_suffix(".npz"), reference_codes=ref_codes,
                        generated_codes=generated, native_pcm=from_native, batch_pcm=batch_pcm)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not (report["batch_vs_native_pcm_equal"] and report["cancel_stop"] == "cancelled" and
            report["recovery_codes_equal"] and report["cap_stop"] == "max_new_tokens"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
