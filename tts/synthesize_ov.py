"""Qwen3-TTS voice cloning via OpenVINO GenAI Text2SpeechPipeline.

Runs the exported IR (models/Qwen3-TTS-12Hz-0.6B-Base-ov) on CPU/GPU/NPU.
Runtime env: openvino-pre (OpenVINO 2026.5 preview build with local NPU
plugin fixes; do NOT reinstall openvino wheels there).

NPU profiles (--npu-profile, only with --device NPU):
  auto    load the locally validated default from runtime/npu_profile.json
  full    all neural submodels on NPU (validated default reference only)
  hybrid  Talker/Predictor on NPU, codec decoder on GPU, reference encoding on CPU
Only profiles validated on this machine are accepted; candidates under test
can be run explicitly through benchmark/npu_bench.py. The NPU path loads the
TTS-local patched GenAI from runtime/openvino_genai (process-local only; the
openvino-pre installation is never modified).

Reference voice follows AGENTS.md: Voice Repository/八重神子.wav (48 kHz),
resampled to 24 kHz float32 as required by OV GenAI (no internal resampling).
ICL cloning mode: ref_audio + ref_text from assets/reference.json.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models" / "Qwen3-TTS-12Hz-0.6B-Base-ov"
REFERENCE_META = ROOT / "assets" / "reference.json"
TARGET_SR = 24000
RUNTIME_DIR = ROOT / "runtime"
LOCAL_GENAI_DIR = RUNTIME_DIR / "openvino_genai"
PROFILE_FILE = RUNTIME_DIR / "npu_profile.json"
PRE_ENV = Path("C:/Users/78161/miniconda3/envs/openvino-pre")
NPU_TOKEN_CAP = 256


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def setup_local_genai():
    """Point this process at the TTS-local patched GenAI + matching Tokenizers.

    Must run before the first openvino_genai import. Nothing is installed or
    replaced in openvino-pre; the override is process-local.
    """
    if not (LOCAL_GENAI_DIR / "__init__.py").exists():
        raise SystemExit(
            f"[error] TTS-local GenAI not found at {LOCAL_GENAI_DIR}. "
            "Build it first (runs/tts-npu-20261114/build-genai.ps1) and package "
            "the artifacts into runtime/openvino_genai."
        )
    sys.path.insert(0, str(RUNTIME_DIR))
    tok_dll = PRE_ENV / "Lib" / "site-packages" / "openvino_tokenizers" / "lib" / "openvino_tokenizers.dll"
    if tok_dll.exists():
        os.environ["OPENVINO_TOKENIZERS_PATH_GENAI"] = str(tok_dll)
    # Help the loader find the preview Runtime DLLs for the local GenAI dll.
    os.environ["PATH"] = str(PRE_ENV / "Lib" / "site-packages" / "openvino" / "libs") + os.pathsep + os.environ.get("PATH", "")
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(str(PRE_ENV / "Lib" / "site-packages" / "openvino" / "libs"))


def load_profile(name):
    data = json.loads(PROFILE_FILE.read_text(encoding="utf-8")) if PROFILE_FILE.exists() else {}
    profiles = data.get("profiles", {})
    if name == "auto":
        name = data.get("default_profile")
        if not name:
            raise SystemExit("[error] no validated default NPU profile; available: "
                             + (", ".join(sorted(profiles)) or "(none)")
                             + ". Use --device GPU meanwhile.")
    if name not in profiles:
        raise SystemExit(f"[error] NPU profile '{name}' is not validated on this machine; available: "
                         + (", ".join(sorted(profiles)) or "(none)")
                         + ". Candidates under test: benchmark/npu_bench.py.")
    entry = profiles[name]
    if entry.get("status") != "validated":
        raise SystemExit(f"[error] NPU profile '{name}' is not validated (status={entry.get('status')}).")
    return name, entry


def build_pipeline_properties(profile_entry, cache_dir):
    props = {"CACHE_DIR": str(cache_dir)}
    model_props = {}
    for role, dev in profile_entry.get("devices", {}).items():
        model_props.setdefault(role, {})["TTS_DEVICE"] = dev
    for role, extra in profile_entry.get("role_props", {}).items():
        model_props.setdefault(role, {}).update(extra)
    if profile_entry.get("decoder_chunk") is not None:
        model_props.setdefault("codec_decoder", {})["TTS_DECODER_CHUNK"] = int(profile_entry["decoder_chunk"])
    if model_props:
        props["MODEL_PROPERTIES"] = model_props
    return props


def parse_perf_lines(lines):
    stages = {}
    stop_reason, frames = None, None
    for line in lines:
        line = line.strip()
        if "stop_reason=" in line:
            for part in line.split():
                if part.startswith("stop_reason="):
                    stop_reason = part.split("=", 1)[1]
                elif part.startswith("generated_frames="):
                    frames = int(part.split("=", 1)[1])
        if not line.startswith("[QWEN3_TTS_PERF]"):
            continue
        body = line[len("[QWEN3_TTS_PERF]"):].strip()
        if body.startswith("Per-component") or body.startswith("Total accumulated") or body.startswith("stop_reason="):
            continue
        try:
            name_part, rest = body.split("[", 1)
            device, rest2 = rest.split("]", 1)
            ms_part, calls_part = rest2.split("(x", 1)
            ms = float(ms_part.strip().rstrip(":").strip())
            calls = int(calls_part.split(",")[0].strip())
            stages[name_part.strip()] = {"device": device.strip(), "ms": round(ms, 2), "calls": calls}
        except (ValueError, IndexError):
            continue
    return stages, stop_reason, frames


class StdoutTee:
    def __init__(self, stream):
        self.stream = stream
        self.lines = []

    def write(self, s):
        self.stream.write(s)
        self.lines.extend(s.splitlines())
        return len(s)

    def flush(self):
        self.stream.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


def load_reference(audio_path=None, ref_text=None):
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    import openvino as ov

    meta = json.loads(REFERENCE_META.read_text(encoding="utf-8"))
    audio_path = Path(audio_path) if audio_path else ROOT / meta["audio"]
    text = ref_text if ref_text is not None else meta["text"]
    audio, sr = sf.read(audio_path, dtype="float32", always_2d=False)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if sr != TARGET_SR:
        audio = resample_poly(audio, TARGET_SR, sr).astype(np.float32)
    return ov.Tensor(np.ascontiguousarray(audio, dtype=np.float32)), text


def loaded_binaries():
    import psutil
    out = {}
    for m in psutil.Process().memory_maps():
        p = m.path.replace("\\", "/")
        low = p.lower()
        if low.endswith((".dll", ".pyd")) and any(k in low for k in ("openvino", "tokenizers")):
            out[p] = sha256(p)
    return out


def main():
    parser = argparse.ArgumentParser(description="Qwen3-TTS OV GenAI voice clone")
    parser.add_argument("--device", default="CPU", help="CPU | GPU | NPU (OV device name)")
    parser.add_argument("--npu-profile", default="auto", choices=["auto", "full", "hybrid"],
                        help="NPU device profile (only with --device NPU)")
    parser.add_argument("--text", required=True)
    parser.add_argument("--language", default="Chinese")
    parser.add_argument("--ref-audio", default=None)
    parser.add_argument("--ref-text", default=None)
    parser.add_argument("--model-dir", default=str(MODEL_DIR))
    parser.add_argument("--cache-dir", default=None, help="OV model cache dir (default: benchmark/ov_cache/<device>)")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--out", default=str(ROOT / "outputs" / "output_ov.wav"))
    parser.add_argument("--evidence", default=None, help="write NPU evidence JSON to this path")
    args = parser.parse_args()

    device = args.device.upper()
    if args.npu_profile != "auto" and device != "NPU":
        raise SystemExit("[error] --npu-profile only applies to --device NPU")

    profile_name, profile_entry = (None, None)
    if device == "NPU":
        profile_name, profile_entry = load_profile(args.npu_profile)
        requested_tokens = args.max_new_tokens if args.max_new_tokens is not None else NPU_TOKEN_CAP
        if int(requested_tokens) > NPU_TOKEN_CAP:
            raise SystemExit(
                f"[error] NPU max_new_tokens request {requested_tokens} exceeds "
                f"the validated cap {NPU_TOKEN_CAP}; no output was written"
            )

        reference_meta = json.loads(REFERENCE_META.read_text(encoding="utf-8"))
        default_reference = (ROOT / reference_meta["audio"]).resolve()
        requested_reference = (
            Path(args.ref_audio).expanduser().resolve()
            if args.ref_audio is not None
            else default_reference
        )
        if profile_name == "full" and (
            requested_reference != default_reference
            or (args.ref_text is not None and args.ref_text != reference_meta["text"])
        ):
            raise SystemExit(
                "[error] NPU profile 'full' is validated only for the default "
                "reference audio and transcript; use --npu-profile hybrid or "
                "--device GPU with --ref-text for another reference"
            )
        if requested_reference != default_reference and args.ref_text is None:
            raise SystemExit(
                "[error] a non-default reference audio requires an explicit --ref-text"
            )
        setup_local_genai()
        os.environ["OV_GENAI_QWEN_TTS_PERF"] = "1"
        perf_json = Path(args.evidence).with_suffix(".perf.json") if args.evidence else ROOT / "outputs" / "npu_perf.json"
        perf_json.parent.mkdir(parents=True, exist_ok=True)
        os.environ["OV_GENAI_QWEN_TTS_PERF_JSON"] = str(perf_json)

    import numpy as np
    import openvino as ov
    import openvino_genai as genai
    import soundfile as sf

    cache_dir = Path(args.cache_dir) if args.cache_dir else ROOT / "benchmark" / "ov_cache" / device.lower()
    cache_dir.mkdir(parents=True, exist_ok=True)

    tee = StdoutTee(sys.stdout)
    if device == "NPU":
        sys.stdout = tee

    exit_code = 0
    report = {"backend": "openvino_genai", "device": device, "npu_profile": profile_name}
    try:
        ref_audio, ref_text = load_reference(args.ref_audio, args.ref_text)

        if device == "NPU":
            props = build_pipeline_properties(profile_entry, cache_dir)
        else:
            props = {"CACHE_DIR": str(cache_dir)}

        start = time.perf_counter()
        pipe = genai.Text2SpeechPipeline(args.model_dir, device, **props)
        load_seconds = time.perf_counter() - start

        # Inherit the checkpoint's sampling defaults; override only what the
        # caller asked for. NPU runs are capped at 256 generated tokens.
        config = pipe.get_generation_config()
        config.language = args.language
        config.ref_audio = ref_audio
        config.ref_text = ref_text
        if args.seed is not None:
            config.rng_seed = args.seed
        if device == "NPU":
            requested = args.max_new_tokens if args.max_new_tokens is not None else NPU_TOKEN_CAP
            config.max_new_tokens = int(requested)
        elif args.max_new_tokens is not None:
            config.max_new_tokens = args.max_new_tokens

        start = time.perf_counter()
        result = pipe.generate(args.text, generation_config=config)
        gen_seconds = time.perf_counter() - start

        speech = np.array(result.speeches[0].data, dtype=np.float32).reshape(-1)
        sr = result.output_sample_rate
        duration = len(speech) / sr
        finite = bool(np.isfinite(speech).all())
        rms = float(np.sqrt(np.mean(speech**2))) if len(speech) else 0.0
        clip_ratio = float(np.mean(np.abs(speech) >= 0.999)) if len(speech) else 0.0

        stages, stop_reason, frames = ({}, None, None)
        if device == "NPU":
            perf_path = Path(os.environ.get("OV_GENAI_QWEN_TTS_PERF_JSON", ""))
            if perf_path.exists():
                pj = json.loads(perf_path.read_text(encoding="utf-8"))
                stages = pj.get("stages", {})
                stop_reason = pj.get("stop_reason")
                frames = pj.get("generated_frames")
        report.update({
            "genai_version": genai.get_version(),
            "genai_module": str(genai.__file__),
            "sample_rate": sr,
            "audio_seconds": round(duration, 3),
            "model_load_seconds": round(load_seconds, 3),
            "generate_seconds": round(gen_seconds, 3),
            "rtf": round(gen_seconds / duration, 3) if duration > 0 else None,
            "finite_samples": finite,
            "rms": round(rms, 4),
            "clip_ratio": round(clip_ratio, 6),
            "stop_reason": stop_reason,
            "generated_frames": frames,
            "stages": stages,
            "cache_dir": str(cache_dir),
        })

        sane = finite and len(speech) > 0 and duration > 0 and rms >= 1e-3 and clip_ratio < 0.01
        if device == "NPU" and stop_reason == "max_new_tokens":
            print("[error] NPU generation hit the token cap without EOS; output not written", file=sys.stderr)
            exit_code = 3
        elif not sane:
            print("[error] output failed sanity check; output not written", file=sys.stderr)
            exit_code = 2
        else:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(out_path, speech, sr)
            report["out"] = str(out_path)
    except Exception as exc:  # noqa: BLE001
        report["error"] = f"{type(exc).__name__}: {exc}"
        print(f"[error] {report['error']}", file=sys.stderr)
        exit_code = 1
    finally:
        if device == "NPU":
            sys.stdout = tee.stream
            try:
                import psutil
                mi = psutil.Process().memory_info()
                report["peak_working_set_mb"] = round(getattr(mi, "peak_wset", mi.rss) / 1e6, 1)
            except Exception:  # noqa: BLE001
                pass
            try:
                report["loaded_binaries"] = loaded_binaries()
            except Exception:  # noqa: BLE001
                pass
            if args.evidence:
                Path(args.evidence).parent.mkdir(parents=True, exist_ok=True)
                Path(args.evidence).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()

