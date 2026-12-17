"""Run TTS device candidates in isolated Python processes.

Each candidate is launched through npu_bench.py in a new interpreter and gets
its own cache directory.  This keeps OpenVINO singleton state, compiled-model
caches, and Windows process-peak memory (``peak_wset``) out of neighboring
candidates.  The combined JSON report points to each child report and log.
"""
import argparse
import datetime as dt
import json
import os
import re
import secrets
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUN_DIR = ROOT / "runs" / "tts-npu-20261114"
NPU_BENCH = ROOT / "benchmark" / "npu_bench.py"
TEXT = "今天天气真不错，我们下午一起去公园散步吧。"
LANGUAGE = "Chinese"
SAFE_COMPONENT = re.compile(r"^[A-Za-z0-9_.-]+$")


def utc_now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def require_safe_component(kind, value):
    if not SAFE_COMPONENT.fullmatch(value):
        raise SystemExit(
            f"[error] {kind} {value!r} must contain only letters, digits, '.', '_', or '-'"
        )


def write_report(path, report):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def validate_spec(cid, spec):
    if not isinstance(spec, dict):
        raise SystemExit(f"[error] candidate {cid} spec must be an object")
    device = str(spec.get("device", "")).upper()
    if device not in {"CPU", "GPU", "NPU"}:
        raise SystemExit(f"[error] candidate {cid} has invalid device {device!r}")

    devices = spec.get("devices", {})
    if not isinstance(devices, dict):
        raise SystemExit(f"[error] candidate {cid} devices must be an object")
    for role, role_device in devices.items():
        if not isinstance(role, str) or str(role_device).upper() not in {
            "CPU",
            "GPU",
            "NPU",
        }:
            raise SystemExit(
                f"[error] candidate {cid} has invalid device mapping {role}={role_device!r}"
            )

    env = spec.get("env", {})
    if env is not None and not isinstance(env, dict):
        raise SystemExit(f"[error] candidate {cid} env must be an object")
    for name, value in (env or {}).items():
        if not isinstance(name, str) or not name or "=" in name:
            raise SystemExit(f"[error] candidate {cid} has invalid env name {name!r}")
        if value is not None and not isinstance(value, (str, int, float, bool)):
            raise SystemExit(
                f"[error] candidate {cid} env {name!r} must be scalar or null"
            )


def child_paths(out_dir, cid, tag):
    stem = f"{cid}_{tag}"
    return {
        "report": out_dir / f"{stem}.json",
        "wav": out_dir / f"{stem}.wav",
        "perf": out_dir / f"{stem}.perf.json",
        "log": out_dir / f"{stem}.log",
    }


def worker_command(args, cid, cache_dir):
    command = [
        args.python,
        "-B",
        "-X",
        "utf8",
        str(NPU_BENCH),
        "--candidates",
        cid,
        "--candidates-file",
        str(Path(args.candidates_file).resolve()),
        "--tag",
        args.tag,
        "--rounds",
        str(args.rounds),
        "--warmup",
        str(args.warmup),
        "--timed",
        str(args.timed),
        "--out-dir",
        str(Path(args.out_dir).resolve()),
        "--cache-dir",
        str(cache_dir),
        "--text",
        args.text,
        "--language",
        args.language,
    ]
    if args.profile:
        command.append("--profile")
    if args.overwrite:
        command.append("--overwrite")
    return command


def summarize_child(child_report):
    keys = (
        "status",
        "stage",
        "device",
        "load_seconds",
        "p50_seconds",
        "p95_seconds",
        "median_rtf",
        "peak_working_set_mb",
        "cache_dir",
        "pid",
        "genai_module",
        "perf_json",
    )
    return {key: child_report.get(key) for key in keys}


def candidate_environment(spec):
    env = os.environ.copy()
    for name, value in (spec.get("env") or {}).items():
        if value is None:
            env.pop(name, None)
        elif isinstance(value, bool):
            env[name] = "1" if value else "0"
        else:
            env[name] = str(value)
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", required=True, help="comma-separated ids")
    parser.add_argument(
        "--candidates-file", default=str(RUN_DIR / "candidates.json")
    )
    parser.add_argument("--tag", required=True, help="measurement tag")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--timed", type=int, default=10)
    parser.add_argument("--out-dir", default=str(RUN_DIR / "optimize"))
    parser.add_argument(
        "--cache-root", default=str(RUN_DIR / "cache" / "device-grid")
    )
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--text", default=TEXT)
    parser.add_argument("--language", default=LANGUAGE)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--stop-on-error", action="store_true")
    args = parser.parse_args()

    if args.rounds < 1 or args.warmup < 0 or args.timed < 1:
        raise SystemExit("[error] require rounds>=1, warmup>=0, and timed>=1")
    require_safe_component("tag", args.tag)

    candidates = [
        candidate.strip()
        for candidate in args.candidates.split(",")
        if candidate.strip()
    ]
    if not candidates:
        raise SystemExit("[error] --candidates must name at least one candidate")
    duplicates = sorted({cid for cid in candidates if candidates.count(cid) > 1})
    if duplicates:
        raise SystemExit(f"[error] duplicate candidates: {', '.join(duplicates)}")

    candidates_file = Path(args.candidates_file).resolve()
    specs = json.loads(candidates_file.read_text(encoding="utf-8"))
    for cid in candidates:
        require_safe_component("candidate", cid)
        if cid not in specs:
            raise SystemExit(
                f"[error] unknown candidate {cid}; available: {sorted(specs)}"
            )
        validate_spec(cid, specs[cid])

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / f"device-grid_{args.tag}.json"

    expected_outputs = [report_path]
    for cid in candidates:
        expected_outputs.extend(child_paths(out_dir, cid, args.tag).values())
    existing = [path for path in expected_outputs if path.exists()]
    if existing and not args.overwrite:
        rendered = "\n".join(str(path) for path in existing)
        raise SystemExit(
            "[error] refusing to overwrite existing evidence; choose a new tag/out-dir "
            f"or pass --overwrite:\n{rendered}"
        )

    run_id = (
        dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + "-"
        + secrets.token_hex(4)
    )
    run_cache_root = Path(args.cache_root).resolve() / args.tag / run_id
    report = {
        "schema_version": 1,
        "kind": "tts_device_grid_process_orchestrator",
        "run_id": run_id,
        "tag": args.tag,
        "status": "planned" if args.dry_run else "running",
        "started_at_utc": utc_now(),
        "completed_at_utc": None,
        "python_executable": args.python,
        "candidates_file": str(candidates_file),
        "out_dir": str(out_dir),
        "cache_root": str(run_cache_root),
        "protocol": {
            "process_per_candidate": True,
            "cache_per_candidate": True,
            "candidate_env_preapplied_at_process_launch": True,
            "rounds": args.rounds,
            "warmup_per_round": args.warmup,
            "timed_per_round": args.timed,
            "profile": bool(args.profile),
            "peak_working_set_scope": "one candidate process",
        },
        "candidates": [],
    }

    for cid in candidates:
        spec = specs[cid]
        cache_dir = run_cache_root / cid
        paths = child_paths(out_dir, cid, args.tag)
        entry = {
            "candidate": cid,
            "status": "pending" if not args.dry_run else "planned",
            "device": str(spec.get("device", "")).upper(),
            "devices": spec.get("devices", {}),
            "candidate_env_names": sorted((spec.get("env") or {}).keys()),
            "candidate_env_preapplied": True,
            "cache_dir": str(cache_dir),
            "report_path": str(paths["report"]),
            "log_path": str(paths["log"]),
            "wav_path": str(paths["wav"]),
            "perf_json": str(paths["perf"]),
            "command": worker_command(args, cid, cache_dir),
            "returncode": None,
            "duration_seconds": None,
            "child": None,
        }
        report["candidates"].append(entry)

    write_report(report_path, report)
    if args.dry_run:
        report["status"] = "dry_run"
        report["completed_at_utc"] = utc_now()
        write_report(report_path, report)
        print(report_path)
        return 0

    failure_seen = False
    try:
        for entry in report["candidates"]:
            if failure_seen and args.stop_on_error:
                entry["status"] = "skipped"
                continue

            cid = entry["candidate"]
            paths = child_paths(out_dir, cid, args.tag)
            entry["status"] = "running"
            write_report(report_path, report)
            log_path = Path(entry["log_path"])
            started = time.perf_counter()
            worker_env = candidate_environment(specs[cid])
            try:
                with log_path.open("w", encoding="utf-8", errors="replace") as log:
                    completed = subprocess.run(
                        entry["command"],
                        cwd=ROOT,
                        env=worker_env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=False,
                    )
            except OSError as exc:
                entry["status"] = "error"
                entry["launch_error"] = f"{type(exc).__name__}: {exc}"
                entry["duration_seconds"] = time.perf_counter() - started
                failure_seen = True
                write_report(report_path, report)
                print(f"[{cid}] error launching worker: {entry['launch_error']}")
                continue
            entry["duration_seconds"] = time.perf_counter() - started
            entry["returncode"] = completed.returncode

            child_report = None
            if paths["report"].exists():
                try:
                    child_report = json.loads(
                        paths["report"].read_text(encoding="utf-8")
                    )
                    entry["child"] = summarize_child(child_report)
                except Exception as exc:  # noqa: BLE001
                    entry["report_parse_error"] = f"{type(exc).__name__}: {exc}"

            child_ok = bool(
                completed.returncode == 0
                and child_report is not None
                and child_report.get("status") == "ok"
            )
            entry["status"] = "ok" if child_ok else "error"
            failure_seen = failure_seen or not child_ok
            write_report(report_path, report)
            print(
                f"[{cid}] {entry['status']} rc={completed.returncode} "
                f"elapsed={entry['duration_seconds']:.1f}s",
                flush=True,
            )
    except KeyboardInterrupt:
        report["status"] = "interrupted"
        report["completed_at_utc"] = utc_now()
        write_report(report_path, report)
        raise

    statuses = [entry["status"] for entry in report["candidates"]]
    if all(status == "ok" for status in statuses):
        report["status"] = "ok"
    elif any(status == "ok" for status in statuses):
        report["status"] = "partial"
    else:
        report["status"] = "error"
    report["completed_at_utc"] = utc_now()
    write_report(report_path, report)
    print(report_path)
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
