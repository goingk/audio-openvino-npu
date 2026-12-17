"""Validation driver: generate paired control/candidate WAVs for the final set.

Runs the GPU control (G) and a candidate over validate/final_sentences.json,
writing paired WAVs + a pairs.json for quality_eval.py, then transcribes all
WAVs with the ASR preview FP16 GPU path and runs quality_eval.py.

Usage (openvino-pre python):
  python -B -X utf8 benchmark/validate_candidate.py --candidate F --tag final
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / "runs" / "tts-npu-20261114"
sys.path.insert(0, str(ROOT))
import synthesize_ov as sov

PY = sys.executable


def gen_wavs(candidate, spec, sentences, out_dir, tag):
    import numpy as np
    import openvino as ov
    import openvino_genai as genai
    import soundfile as sf

    device = spec["device"].upper()
    cache = RUN / "cache" / f"validate-{tag}-{candidate}"
    cache.mkdir(parents=True, exist_ok=True)
    if device == "NPU":
        import os
        os.environ["OV_GENAI_QWEN_TTS_PERF"] = "1"
    props = sov.build_pipeline_properties(spec, cache) if device == "NPU" else {"CACHE_DIR": str(cache)}
    pipe = genai.Text2SpeechPipeline(str(sov.MODEL_DIR), device, **props)
    pairs = []
    for s in sentences:
        ref_audio, ref_text = sov.load_reference()
        c = pipe.get_generation_config()
        c.language = s["language"]
        c.ref_audio = ref_audio
        c.ref_text = ref_text
        c.rng_seed = 1234
        c.max_new_tokens = 256
        result = pipe.generate(s["text"], generation_config=c)
        speech = np.array(result.speeches[0].data, dtype=np.float32).reshape(-1)
        sr = result.output_sample_rate
        wav = out_dir / f"{candidate}_{s['id']}.wav"
        sf.write(wav, speech, sr)
        pairs.append({"id": s["id"], "text": s["text"], "language": s["language"],
                      "wav": str(wav), "audio_seconds": len(speech) / sr})
        print(f"[{candidate}] {s['id']}: {len(speech)/sr:.2f}s", flush=True)
    return pairs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--tag", default="final")
    parser.add_argument("--sentences", default=str(RUN / "validate" / "final_sentences.json"))
    args = parser.parse_args()

    specs = json.loads((RUN / "candidates.json").read_text(encoding="utf-8"))
    sentences = json.loads(Path(args.sentences).read_text(encoding="utf-8"))
    out_dir = RUN / "validate" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    sov.setup_local_genai()
    control_pairs = gen_wavs("G", specs["G"], sentences, out_dir, args.tag)
    cand_pairs = gen_wavs(args.candidate, specs[args.candidate], sentences, out_dir, args.tag)

    pairs = []
    for cp, cc in zip(control_pairs, cand_pairs):
        pairs.append({"id": cp["id"], "text": cp["text"], "language": cp["language"],
                      "control_wav": cp["wav"], "candidate_wav": cc["wav"]})
    pairs_path = out_dir / "pairs.json"
    pairs_path.write_text(json.dumps(pairs, ensure_ascii=False, indent=2), encoding="utf-8")

    all_wavs = [p["control_wav"] for p in pairs] + [p["candidate_wav"] for p in pairs]
    transcripts_path = out_dir / "transcripts.json"
    r = subprocess.run([PY, "-B", "-X", "utf8", str(ROOT / "benchmark" / "asr_transcribe.py"),
                        "--wavs", json.dumps(all_wavs), "--out", str(transcripts_path)], cwd=str(ROOT))
    if r.returncode != 0:
        print("[warn] transcription had failures", flush=True)
    transcripts = json.loads(transcripts_path.read_text(encoding="utf-8"))
    by_path = {t["path"]: t["transcript"] for t in transcripts["results"]}
    paired_transcripts = []
    for p in pairs:
        paired_transcripts.append({"id": p["id"],
                                   "control_text": by_path.get(p["control_wav"], ""),
                                   "candidate_text": by_path.get(p["candidate_wav"], "")})
    pt_path = out_dir / "paired_transcripts.json"
    pt_path.write_text(json.dumps(paired_transcripts, ensure_ascii=False, indent=2), encoding="utf-8")

    ref_wav = ROOT / "Voice Repository" / "八重神子.wav"
    quality_path = out_dir / "quality.json"
    r = subprocess.run([PY, "-B", "-X", "utf8", str(ROOT / "benchmark" / "quality_eval.py"),
                        "--pairs", str(pairs_path), "--ref-wav", str(ref_wav),
                        "--transcripts", str(pt_path), "--out", str(quality_path)], cwd=str(ROOT))
    print(f"quality report -> {quality_path} (exit {r.returncode})", flush=True)
    raise SystemExit(r.returncode)


if __name__ == "__main__":
    main()

