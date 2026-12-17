"""Benchmark one Qwen3-TTS device candidate in an isolated process.

Candidates are loaded from runs/tts-npu-20261114/candidates.json.  Each spec
may set an ``env`` mapping; those values are applied before OpenVINO or GenAI
is imported.  Multi-candidate invocations are delegated to device_grid.py so
every candidate gets a fresh Python process and a fresh cache directory.

Usage (openvino-pre Python):
  python -B -X utf8 benchmark/npu_bench.py --candidates H1 --tag h1-r1
  python -B -X utf8 benchmark/device_grid.py --candidates GGG,GGN,NNG,NNN --tag grid-r1
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUN_DIR = ROOT / "runs" / "tts-npu-20261114"
# When this file is launched directly, Python places benchmark/ rather than
# the repository root at sys.path[0].  synthesize_ov lives at the root.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TEXT = "今天天气真不错，我们下午一起去公园散步吧。"
LANGUAGE = "Chinese"
SEED = 1234
MAX_NEW_TOKENS = 256
WARMUP = 3
TIMED = 10
ROUNDS = 2
SAFE_COMPONENT = re.compile(r"^[A-Za-z0-9_.-]+$")


def percentile(values, q):
    if not values:
        return None
    ordered = sorted(values)
    k = (len(ordered) - 1) * q / 100.0
    lower = int(k)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (k - lower)


def apply_candidate_env(spec):
    """Apply scalar candidate env values without importing OpenVINO."""
    raw_env = spec.get("env", {})
    if raw_env is None:
        raw_env = {}
    if not isinstance(raw_env, dict):
        raise ValueError("candidate env must be a JSON object")

    applied = {}
    for name, value in raw_env.items():
        if not isinstance(name, str) or not name or "=" in name:
            raise ValueError(f"invalid environment variable name: {name!r}")
        if value is None:
            os.environ.pop(name, None)
            applied[name] = None
        elif isinstance(value, bool):
            text_value = "1" if value else "0"
            os.environ[name] = text_value
            applied[name] = text_value
        elif isinstance(value, (str, int, float)):
            text_value = str(value)
            os.environ[name] = text_value
            applied[name] = text_value
        else:
            raise ValueError(f"environment variable {name!r} must be scalar or null")
    return applied


def run_candidate(cid, spec, tag, rounds, warmup, timed, skip_cold, profile,
                  text, language, out_dir, cache_dir_arg=None):
    device = str(spec.get("device", "")).upper()
    if device not in {"CPU", "GPU", "NPU"}:
        raise SystemExit(f"[error] {cid}: unsupported base device {device!r}")

    cache_dir = Path(cache_dir_arg) if cache_dir_arg else RUN_DIR / "cache" / tag / cid
    cache_dir = cache_dir.resolve()
    report = {
        "schema_version": 1,
        "kind": "tts_candidate_benchmark",
        "candidate": cid,
        "tag": tag,
        "device": device,
        "spec": spec,
        "text": text,
        "language": language,
        "seed": SEED,
        "max_new_tokens": MAX_NEW_TOKENS,
        "warmup": warmup,
        "timed": timed,
        "rounds": rounds,
        "skip_cold": bool(skip_cold),
        "cache_dir": str(cache_dir),
        "pid": os.getpid(),
        "single_candidate_process": True,
        "python_executable": sys.executable,
        "candidate_env": {},
        "env_applied_before_openvino_imports": True,
        "status": "error",
        "stage": "init",
    }

    sov = None
    tee = None
    profile_enabled = False
    exit_code = 0
    try:
        # This must happen before openvino/openvino_genai are imported.
        report["candidate_env"] = apply_candidate_env(spec)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_empty = not any(cache_dir.iterdir())
        report["cache_empty_at_start"] = cache_empty

        profile_enabled = bool(profile or device == "NPU")
        if profile_enabled:
            os.environ["OV_GENAI_QWEN_TTS_PERF"] = "1"
            perf_json = out_dir / f"{cid}_{tag}.perf.json"
            os.environ["OV_GENAI_QWEN_TTS_PERF_JSON"] = str(perf_json)
            perf_json.unlink(missing_ok=True)
            report["perf_json"] = str(perf_json)

        # synthesize_ov has no module-level OpenVINO imports, so importing it
        # here is safe after candidate environment variables are installed.
        import synthesize_ov as sov

        # A benchmark may pin an explicit GenAI build (for example the verified
        # clean rebuild) instead of the mutable runtime/openvino_genai package.
        # The override must be installed before any openvino_genai import.
        genai_override = os.environ.get("OV_TTS_GENAI_ROOT")
        if genai_override:
            if "openvino_genai" in sys.modules:
                raise RuntimeError(
                    "OV_TTS_GENAI_ROOT requires a fresh process: openvino_genai "
                    "was already imported"
                )
            override_root = Path(genai_override).expanduser().resolve()
            package_dir = (
                override_root
                if override_root.name == "openvino_genai"
                else override_root / "openvino_genai"
            )
            if not (package_dir / "__init__.py").is_file():
                raise FileNotFoundError(
                    f"OV_TTS_GENAI_ROOT does not contain openvino_genai: {override_root}"
                )
            report["genai_root_override"] = str(package_dir.parent)
            sov.RUNTIME_DIR = package_dir.parent
            sov.LOCAL_GENAI_DIR = package_dir

        needs_model_properties = bool(
            device == "NPU"
            or spec.get("devices")
            or spec.get("role_props")
            or spec.get("decoder_chunk") is not None
        )
        if needs_model_properties:
            sov.setup_local_genai()

        import numpy as np
        import openvino_genai as genai
        import soundfile as sf

        props = (
            sov.build_pipeline_properties(spec, cache_dir)
            if needs_model_properties
            else {"CACHE_DIR": str(cache_dir)}
        )
        tee = sov.StdoutTee(sys.stdout)
        if profile_enabled:
            sys.stdout = tee

        report["stage"] = "load"
        model_dir = Path(spec.get("model_dir", sov.MODEL_DIR)).resolve()
        if not model_dir.is_dir():
            raise FileNotFoundError(f"candidate model directory not found: {model_dir}")
        report["model_dir"] = str(model_dir)
        start = time.perf_counter()
        pipe = genai.Text2SpeechPipeline(str(model_dir), device, **props)
        report["load_seconds"] = time.perf_counter() - start
        report["load_kind"] = "cold" if cache_empty else "hot"
        report["genai_version"] = genai.get_version()
        report["genai_module"] = str(genai.__file__)
        print(f"[{cid}] {report['load_kind']} load {report['load_seconds']:.3f}s", flush=True)

        base_config = pipe.get_generation_config()
        report["sampling"] = {
            key: getattr(base_config, key)
            for key in (
                "do_sample",
                "temperature",
                "top_k",
                "top_p",
                "repetition_penalty",
                "subtalker_dosample",
                "subtalker_temperature",
                "subtalker_top_k",
                "subtalker_top_p",
            )
            if hasattr(base_config, key)
        }

        def make_request():
            # End-to-end: reference audio read + resample through ready samples.
            request_start = time.perf_counter()
            ref_audio, ref_text = sov.load_reference()
            config = pipe.get_generation_config()
            config.language = language
            config.ref_audio = ref_audio
            config.ref_text = ref_text
            config.rng_seed = SEED
            config.max_new_tokens = MAX_NEW_TOKENS
            result = pipe.generate(text, generation_config=config)
            speech = np.array(result.speeches[0].data, dtype=np.float32).reshape(-1)
            elapsed = time.perf_counter() - request_start
            return elapsed, speech, result.output_sample_rate

        all_samples = []
        last_speech, last_sr = None, None
        for rnd in range(rounds):
            for index in range(warmup + timed):
                report["stage"] = f"round{rnd}_run{index}"
                elapsed, speech, sample_rate = make_request()
                duration = len(speech) / sample_rate
                kind = "warmup" if index < warmup else "timed"
                print(
                    f"[{cid}] r{rnd} {kind} {index}: {elapsed:.3f}s "
                    f"audio {duration:.3f}s",
                    flush=True,
                )
                if index >= warmup:
                    stages, stop_reason, frames = ({}, None, None)
                    if profile_enabled:
                        perf_path = Path(os.environ.get("OV_GENAI_QWEN_TTS_PERF_JSON", ""))
                        if perf_path.exists():
                            perf = json.loads(perf_path.read_text(encoding="utf-8"))
                            stages = perf.get("stages", {})
                            stop_reason = perf.get("stop_reason")
                            frames = perf.get("generated_frames")
                    sample = {
                        "round": rnd,
                        "seconds": elapsed,
                        "audio_seconds": duration,
                        "rtf": elapsed / duration if duration > 0 else None,
                        "samples": len(speech),
                        "stop_reason": stop_reason,
                        "generated_frames": frames,
                        "stages": stages,
                    }
                    all_samples.append(sample)
                    last_speech, last_sr = speech, sample_rate

        if not all_samples:
            raise RuntimeError("no timed samples were collected")

        report["stage"] = "write_wav"
        wav_path = out_dir / f"{cid}_{tag}.wav"
        write_start = time.perf_counter()
        sf.write(wav_path, last_speech, last_sr)
        report["wav_write_seconds"] = time.perf_counter() - write_start
        report["wav"] = str(wav_path)

        seconds = [sample["seconds"] for sample in all_samples]
        durations = [sample["audio_seconds"] for sample in all_samples]
        report.update(
            {
                "samples": all_samples,
                "p50_seconds": percentile(seconds, 50),
                "p95_seconds": percentile(seconds, 95),
                "median_audio_seconds": percentile(durations, 50),
                "median_rtf": percentile(
                    [sample["rtf"] for sample in all_samples if sample["rtf"]], 50
                ),
                "stop_reasons": sorted(
                    {str(sample["stop_reason"]) for sample in all_samples}
                ),
                "status": "ok",
                "stage": "done",
            }
        )
    except (Exception, SystemExit) as exc:  # noqa: BLE001
        import traceback

        report["error"] = traceback.format_exc()
        print(f"[{cid}] FAILED: {exc}", flush=True)
        exit_code = 1
    finally:
        if tee is not None:
            sys.stdout = tee.stream
        try:
            import psutil

            memory = psutil.Process().memory_info()
            report["peak_working_set_mb"] = round(
                getattr(memory, "peak_wset", memory.rss) / 1e6, 1
            )
        except Exception:  # noqa: BLE001
            pass
        if profile_enabled and sov is not None:
            try:
                report["loaded_binaries"] = sov.loaded_binaries()
            except Exception:  # noqa: BLE001
                pass

        out_path = out_dir / f"{cid}_{tag}.json"
        out_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(
            f"[{cid}] report -> {out_path} status={report['status']}", flush=True
        )
    return exit_code


def delegate_to_device_grid(args, ids):
    if args.cache_dir:
        raise SystemExit("[error] --cache-dir is only valid for a single candidate")
    if args.skip_cold:
        raise SystemExit(
            "[error] --skip-cold is incompatible with isolated per-candidate caches"
        )
    command = [
        sys.executable,
        "-B",
        "-X",
        "utf8",
        str(ROOT / "benchmark" / "device_grid.py"),
        "--candidates",
        ",".join(ids),
        "--candidates-file",
        args.candidates_file,
        "--tag",
        args.tag,
        "--rounds",
        str(args.rounds),
        "--warmup",
        str(args.warmup),
        "--timed",
        str(args.timed),
        "--out-dir",
        args.out_dir,
        "--text",
        args.text,
        "--language",
        args.language,
    ]
    if args.profile:
        command.append("--profile")
    if args.overwrite:
        command.append("--overwrite")
    return subprocess.call(command, cwd=ROOT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidates",
        required=True,
        help="comma-separated candidate ids; multiple ids use device_grid.py",
    )
    parser.add_argument(
        "--candidates-file", default=str(RUN_DIR / "candidates.json")
    )
    parser.add_argument(
        "--tag", required=True, help="measurement tag for cache and output names"
    )
    parser.add_argument("--rounds", type=int, default=ROUNDS)
    parser.add_argument("--warmup", type=int, default=WARMUP)
    parser.add_argument("--timed", type=int, default=TIMED)
    parser.add_argument(
        "--skip-cold", action="store_true", help="reuse an existing candidate cache"
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="enable per-component timing for GPU/CPU as well as NPU",
    )
    parser.add_argument("--text", default=TEXT)
    parser.add_argument("--language", default=LANGUAGE)
    parser.add_argument("--out-dir", default=str(RUN_DIR / "optimize"))
    parser.add_argument(
        "--cache-dir", default=None, help="explicit cache dir for one worker"
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="allow replacing an existing candidate report/WAV/perf JSON",
    )
    args = parser.parse_args()

    if args.rounds < 1 or args.warmup < 0 or args.timed < 1:
        raise SystemExit("[error] require rounds>=1, warmup>=0, and timed>=1")
    if not SAFE_COMPONENT.fullmatch(args.tag):
        raise SystemExit(
            "[error] tag must contain only letters, digits, '.', '_', or '-'"
        )

    candidates_path = Path(args.candidates_file).resolve()
    specs = json.loads(candidates_path.read_text(encoding="utf-8"))
    ids = [item.strip() for item in args.candidates.split(",") if item.strip()]
    if not ids:
        raise SystemExit("[error] --candidates must name at least one candidate")
    duplicates = sorted({cid for cid in ids if ids.count(cid) > 1})
    if duplicates:
        raise SystemExit(f"[error] duplicate candidates: {', '.join(duplicates)}")
    for cid in ids:
        if not SAFE_COMPONENT.fullmatch(cid):
            raise SystemExit(
                f"[error] invalid candidate id {cid!r}; path-safe ASCII is required"
            )
        if cid not in specs:
            raise SystemExit(
                f"[error] unknown candidate {cid}; available: {sorted(specs)}"
            )

    if len(ids) > 1:
        return delegate_to_device_grid(args, ids)

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cid = ids[0]
    expected_outputs = [
        out_dir / f"{cid}_{args.tag}.json",
        out_dir / f"{cid}_{args.tag}.wav",
        out_dir / f"{cid}_{args.tag}.perf.json",
    ]
    existing = [path for path in expected_outputs if path.exists()]
    if existing and not args.overwrite:
        rendered = "\n".join(str(path) for path in existing)
        raise SystemExit(
            "[error] refusing to overwrite existing evidence; choose a new tag/out-dir "
            f"or pass --overwrite:\n{rendered}"
        )
    return run_candidate(
        cid,
        specs[cid],
        args.tag,
        args.rounds,
        args.warmup,
        args.timed,
        args.skip_cold,
        args.profile,
        args.text,
        args.language,
        out_dir,
        args.cache_dir,
    )


if __name__ == "__main__":
    raise SystemExit(main())
