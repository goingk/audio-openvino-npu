"""Measure synchronous Predictor latency under NPU/GPU alternation order.

The same static Predictor model is compiled for NPU and GPU in one process.
Fixed inputs are bound once per InferRequest, both devices are warmed up, and
each grid cell executes a fixed number of synchronous infer() calls.  Cell
device_order switches in blocks of ``block_size`` calls.

Run with the openvino-pre Python environment.  This script performs hardware
measurement; --help and --dry-run do not import OpenVINO.
"""
import argparse
import datetime as dt
import json
import os
import platform
import secrets
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUN_DIR = ROOT / "runs" / "tts-npu-20261114"
DEFAULT_MODEL = RUN_DIR / "validate" / "predictor_static_dump.xml"
DEVICE_ORDERS = ("NN", "NG", "GN", "GG")
BLOCK_SIZES = (1, 16, 64)
DEVICE_NAMES = {"N": "NPU", "G": "GPU"}


def utc_now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def percentile(values, q):
    if not values:
        return None
    ordered = sorted(values)
    k = (len(ordered) - 1) * q / 100.0
    lower = int(k)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (k - lower)


def timing_summary(values):
    if not values:
        return {
            "call_count": 0,
            "p50_ms": None,
            "p95_ms": None,
            "mean_ms": None,
            "min_ms": None,
            "max_ms": None,
        }
    return {
        "call_count": len(values),
        "p50_ms": percentile(values, 50),
        "p95_ms": percentile(values, 95),
        "mean_ms": sum(values) / len(values),
        "min_ms": min(values),
        "max_ms": max(values),
    }


def write_report(path, report):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def device_for_call(index, device_order, block_size):
    token = device_order[(index // block_size) % len(device_order)]
    return DEVICE_NAMES[token]


def create_input_arrays(model, ov, np, seed):
    rng = np.random.default_rng(seed)
    arrays = {}
    metadata = []
    for port in model.inputs:
        name = port.get_any_name()
        shape = list(port.get_shape())
        dtype = port.get_element_type()
        if name == "inputs_embeds":
            data = rng.standard_normal(shape, dtype=np.float32)
        elif name == "attention_mask":
            data = np.ones(shape, dtype=np.float32)
        elif name == "position_ids":
            data = np.arange(shape[-1], dtype=np.int64).reshape(shape)
        elif name == "step":
            data = np.zeros(shape, dtype=np.int64)
        elif dtype == ov.Type.f32:
            data = np.zeros(shape, dtype=np.float32)
        elif dtype == ov.Type.i64:
            data = np.zeros(shape, dtype=np.int64)
        else:
            raise RuntimeError(f"unsupported input {name}: {dtype}")
        arrays[name] = data
        metadata.append({"name": name, "shape": shape, "dtype": str(dtype)})
    return arrays, metadata


def bind_inputs_once(request, arrays, ov):
    for name, data in arrays.items():
        request.set_tensor(name, ov.Tensor(data))


def execution_devices(compiled):
    try:
        devices = compiled.get_property("EXECUTION_DEVICES")
    except Exception:  # noqa: BLE001
        return []
    if isinstance(devices, str):
        return [devices]
    return [str(device) for device in devices]


def run_warmup(requests, count, device_order, block_size):
    for index in range(count):
        device = device_for_call(index, device_order, block_size)
        requests[device].infer()


def run_cell(requests, device_order, block_size, calls):
    raw = []
    for index in range(calls):
        device = device_for_call(index, device_order, block_size)
        started = time.perf_counter_ns()
        requests[device].infer()
        elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000.0
        raw.append({"index": index, "device": device, "ms": elapsed_ms})

    timings = [call["ms"] for call in raw]
    by_device = {}
    for call in raw:
        by_device.setdefault(call["device"], []).append(call["ms"])
    result = {
        "device_order": device_order,
        "block_size": block_size,
        "call_count": len(raw),
        "devices": sorted({call["device"] for call in raw}),
        "calls_by_device": {
            device: len(values) for device, values in by_device.items()
        },
        "raw_timings_ms": [call["ms"] for call in raw],
        "calls": raw,
    }
    result.update(timing_summary(timings))
    result["by_device"] = {
        device: timing_summary(values) for device, values in by_device.items()
    }
    return result


def build_report(args, report_path, out_path):
    run_id = (
        dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + "-"
        + secrets.token_hex(4)
    )
    cache_root = Path(args.cache_root).resolve() / run_id
    planned_cells = [
        {
            "device_order": order,
            "block_size": block_size,
            "devices": list(
                dict.fromkeys(DEVICE_NAMES[token] for token in order)
            ),
        }
        for order in DEVICE_ORDERS
        for block_size in BLOCK_SIZES
    ]
    return {
        "schema_version": 1,
        "kind": "predictor_device_alternation_grid",
        "run_id": run_id,
        "status": "planned" if args.dry_run else "running",
        "started_at_utc": utc_now(),
        "completed_at_utc": None,
        "host": platform.node(),
        "platform": platform.platform(),
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "pid": os.getpid(),
        "model": str(Path(args.model).resolve()),
        "model_bin": str(Path(args.model).with_suffix(".bin").resolve()),
        "cache_root": str(cache_root),
        "infer_mode": "synchronous InferRequest.infer()",
        "single_process_alternation": True,
        "tensor_binding": "once per request before warmup and all cells",
        "timing_unit": "ms",
        "clock": "time.perf_counter_ns()",
        "seed": args.seed,
        "warmup_per_device": args.warmup,
        "warmup_per_cell": args.warmup,
        "call_count_per_cell": args.calls,
        "device_orders": list(DEVICE_ORDERS),
        "block_sizes": list(BLOCK_SIZES),
        "cells": [],
        "planned_cells": planned_cells,
        "report_path": str(report_path),
        "output_path": str(out_path),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--out", required=True, help="output JSON path")
    parser.add_argument(
        "--cache-root", default=str(RUN_DIR / "cache" / "alternation-grid")
    )
    parser.add_argument(
        "--calls", type=int, default=500, help="timed synchronous calls per cell"
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=50,
        help="warmup calls per device and per grid cell",
    )
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--npu-device", default="NPU")
    parser.add_argument("--gpu-device", default="GPU")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="write the grid schema without importing OpenVINO",
    )
    args = parser.parse_args()

    if args.calls < 1 or args.warmup < 0:
        raise SystemExit("[error] require calls>=1 and warmup>=0")
    model_path = Path(args.model).resolve()
    model_bin = model_path.with_suffix(".bin")
    if not model_path.exists():
        raise SystemExit(f"[error] model not found: {model_path}")
    if not model_bin.exists():
        raise SystemExit(f"[error] model weights not found: {model_bin}")

    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and not args.overwrite:
        raise SystemExit(
            f"[error] refusing to overwrite existing evidence: {out_path}; "
            "choose a new --out or pass --overwrite"
        )
    report = build_report(args, out_path, out_path)
    write_report(out_path, report)

    if args.dry_run:
        report["status"] = "dry_run"
        report["completed_at_utc"] = utc_now()
        write_report(out_path, report)
        print(out_path)
        return 0

    try:
        import numpy as np
        import openvino as ov

        core = ov.Core()
        model = core.read_model(model_path)
        arrays, input_metadata = create_input_arrays(model, ov, np, args.seed)
        report["inputs"] = input_metadata
        report["requested_devices"] = {
            "NPU": args.npu_device,
            "GPU": args.gpu_device,
        }
        report["compile"] = {}
        requests = {}
        for logical_device, requested_device in (
            ("NPU", args.npu_device),
            ("GPU", args.gpu_device),
        ):
            cache_dir = Path(report["cache_root"]) / logical_device.lower()
            cache_dir.mkdir(parents=True, exist_ok=True)
            started = time.perf_counter()
            compiled = core.compile_model(
                model,
                requested_device,
                {
                    "CACHE_DIR": str(cache_dir),
                    "PERFORMANCE_HINT": "LATENCY",
                    "INFERENCE_PRECISION_HINT": "f16",
                },
            )
            compile_seconds = time.perf_counter() - started
            request = compiled.create_infer_request()
            bind_inputs_once(request, arrays, ov)
            requests[logical_device] = request
            report["compile"][logical_device] = {
                "requested_device": requested_device,
                "execution_devices": execution_devices(compiled),
                "cache_dir": str(cache_dir),
                "seconds": compile_seconds,
                "bindings_performed": len(arrays),
            }
            write_report(out_path, report)

        # Warm both compiled requests before any measured switch sequence.
        for logical_device in ("NPU", "GPU"):
            for _ in range(args.warmup):
                requests[logical_device].infer()

        report["tensor_binding_performed_before_warmup"] = True
        write_report(out_path, report)

        for device_order in DEVICE_ORDERS:
            for block_size in BLOCK_SIZES:
                run_warmup(requests, args.warmup, device_order, block_size)
                cell = run_cell(requests, device_order, block_size, args.calls)
                cell["status"] = "ok"
                report["cells"].append(cell)
                write_report(out_path, report)
                print(
                    f"{device_order} block={block_size} calls={cell['call_count']} "
                    f"p50={cell['p50_ms']:.3f}ms p95={cell['p95_ms']:.3f}ms",
                    flush=True,
                )
        report["status"] = "ok"
    except Exception as exc:  # noqa: BLE001
        report["status"] = "error"
        report["error"] = traceback.format_exc()
        print(f"[error] {exc}", file=sys.stderr, flush=True)

    report["completed_at_utc"] = utc_now()
    write_report(out_path, report)
    print(out_path)
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
