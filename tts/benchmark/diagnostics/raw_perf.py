# -*- coding: utf-8 -*-
"""Raw compute benchmark: Intel XPU (Arc B390) vs CPU.

Covers large matmul TFLOPS, small-matmul launch latency, 1M-element GELU,
XPU synchronize floor, and device/WMI metadata. Writes raw_perf_result.json
next to this script.
"""
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime

import torch
import torch.nn.functional as F


HERE = os.path.dirname(os.path.abspath(__file__))
OUT_JSON = os.path.join(HERE, "raw_perf_result.json")

WARMUP = 3
REPEATS = 10


def quantile(values, q):
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    pos = (len(s) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def sync(device_type):
    if device_type == "xpu":
        torch.xpu.synchronize()


def timed(fn, device_type, warmup=WARMUP, repeats=REPEATS):
    """Return per-call wall times. XPU: sync before and after every call."""
    for _ in range(warmup):
        fn()
    sync(device_type)
    times = []
    for _ in range(repeats):
        sync(device_type)
        t0 = time.perf_counter()
        fn()
        sync(device_type)
        times.append(time.perf_counter() - t0)
    return times


def stats(times):
    med = statistics.median(times)
    return {
        "median_s": med,
        "mean_s": statistics.fmean(times),
        "min_s": min(times),
        "max_s": max(times),
        "p95_s": quantile(times, 0.95),
        "stdev_s": statistics.stdev(times) if len(times) > 1 else 0.0,
        "samples_s": times,
    }


def xpu_props():
    if not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        return {"available": False}
    p = torch.xpu.get_device_properties(0)
    fields = [a for a in dir(p) if not a.startswith("_")]
    data = {"available": True, "device_count": torch.xpu.device_count()}
    for name in fields:
        try:
            value = getattr(p, name)
        except Exception as exc:  # pragma: no cover - defensive metadata only
            value = f"<error: {exc}>"
        try:
            json.dumps(value)
            data[name] = value
        except TypeError:
            data[name] = str(value)
    tm = data.get("total_memory")
    if isinstance(tm, (int, float)):
        data["total_memory_gib"] = tm / (1024 ** 3)
    return data


def run_ps(command):
    script = (
        "[Console]::OutputEncoding=[Text.Encoding]::UTF8; "
        "$OutputEncoding=[Text.Encoding]::UTF8; " + command
    )
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
        return {"ok": proc.returncode == 0, "stdout": proc.stdout.strip(), "stderr": proc.stderr.strip()}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def wmi_metadata():
    video_cmd = (
        "Get-CimInstance Win32_VideoController | "
        "Select-Object * -ExcludeProperty CimClass,CimInstanceProperties,CimSystemProperties | "
        "ConvertTo-Json -Depth 4"
    )
    cpu_cmd = (
        "Get-CimInstance Win32_Processor | "
        "Select-Object Name,NumberOfCores,NumberOfLogicalProcessors,MaxClockSpeed | ConvertTo-Json"
    )
    mem_cmd = "Get-CimInstance Win32_ComputerSystem | Select-Object TotalPhysicalMemory | ConvertTo-Json"
    out = {}
    for key, cmd in (("video_controllers", video_cmd), ("processors", cpu_cmd), ("computer_system", mem_cmd)):
        res = run_ps(cmd)
        parsed = None
        if res.get("ok") and res.get("stdout"):
            try:
                parsed = json.loads(res["stdout"])
            except Exception:
                parsed = None
        out[key] = {"raw": res.get("stdout"), "parsed": parsed, "ok": res.get("ok")}
    return out


def bench_matmul(device_type, dtype, n):
    device = torch.device(device_type)
    torch.manual_seed(0)
    a = torch.randn(n, n, device=device, dtype=dtype)
    b = torch.randn(n, n, device=device, dtype=dtype)
    try:
        times = timed(lambda: torch.matmul(a, b), device_type)
    except Exception as exc:
        return {"device": device_type, "dtype": str(dtype).replace("torch.", ""), "n": n, "error": repr(exc)}
    res = {
        "device": device_type,
        "dtype": str(dtype).replace("torch.", ""),
        "n": n,
        "warmup": WARMUP,
        "repeats": REPEATS,
        "flops": 2 * n ** 3,
        "input_mib": 2 * n * n * torch.finfo(dtype).bits / 8 / 1024 ** 2,
    }
    res.update(stats(times))
    res["median_ms"] = res["median_s"] * 1e3
    res["median_us"] = res["median_s"] * 1e6
    res["tflops_median"] = 2 * n ** 3 / res["median_s"] / 1e12
    res["tflops_best"] = 2 * n ** 3 / res["min_s"] / 1e12
    res["gflops_median"] = 2 * n ** 3 / res["median_s"] / 1e9
    return res


def bench_gelu(device_type, dtype, n=1_000_000):
    device = torch.device(device_type)
    torch.manual_seed(0)
    x = torch.randn(n, device=device, dtype=dtype)
    try:
        times = timed(lambda: F.gelu(x), device_type)
    except Exception as exc:
        return {"device": device_type, "dtype": str(dtype).replace("torch.", ""), "n": n, "error": repr(exc)}
    res = {
        "device": device_type,
        "dtype": str(dtype).replace("torch.", ""),
        "n_elements": n,
        "warmup": WARMUP,
        "repeats": REPEATS,
        "note": "out-of-place F.gelu; includes output allocation",
    }
    res.update(stats(times))
    res["median_ms"] = res["median_s"] * 1e3
    res["median_us"] = res["median_s"] * 1e6
    res["melem_per_s_median"] = n / res["median_s"] / 1e6
    return res


def bench_sync_floor():
    times = []
    for _ in range(50):
        t0 = time.perf_counter()
        torch.xpu.synchronize()
        times.append(time.perf_counter() - t0)
    res = {"device": "xpu", "samples": len(times), "note": "empty synchronize() call"}
    res.update(stats(times))
    res["median_us"] = res["median_s"] * 1e6
    res["p95_us"] = res["p95_s"] * 1e6
    return res


def bench_tiny_dispatch():
    """1-element XPU add with sync: lower bound for launch+sync per op."""
    x = torch.zeros(1, device="xpu")
    times = timed(lambda: x.add_(1.0), "xpu", warmup=3, repeats=20)
    res = {"device": "xpu", "op": "x.add_(1.0)", "n_elements": 1}
    res.update(stats(times))
    res["median_us"] = res["median_s"] * 1e6
    return res


def main():
    torch.manual_seed(0)
    print(f"torch {torch.__version__} | python {sys.version.split()[0]} | {platform.platform()}")
    print(f"cpu threads: {torch.get_num_threads()} | interop threads: {torch.get_num_interop_threads()}")

    props = xpu_props()
    print("XPU properties:")
    for k, v in props.items():
        print(f"  {k}: {v}")

    wmi = wmi_metadata()
    print("WMI video controllers:")
    videos = (wmi.get("video_controllers") or {}).get("parsed") or []
    if isinstance(videos, dict):
        videos = [videos]
    for v in videos:
        print(
            f"  {v.get('Name')} | AdapterRAM={v.get('AdapterRAM')} | "
            f"DriverVersion={v.get('DriverVersion')} | PNPDeviceID={v.get('PNPDeviceID')}"
        )

    result = {
        "meta": {
            "timestamp": datetime.now().astimezone().isoformat(),
            "hostname": platform.node(),
            "platform": platform.platform(),
            "python": sys.version,
            "torch": torch.__version__,
            "torch_xpu": getattr(torch.version, "xpu", None),
            "cpu_threads": torch.get_num_threads(),
            "interop_threads": torch.get_num_interop_threads(),
            "warmup": WARMUP,
            "repeats": REPEATS,
            "timer": "time.perf_counter; xpu sync before and after each call",
            "env": {
                "PYTHONIOENCODING": os.environ.get("PYTHONIOENCODING"),
                "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
                "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
            },
        },
        "xpu_properties": props,
        "wmi": wmi,
        "matmul": [],
        "small_matmul": [],
        "gelu": [],
        "sync_floor": None,
        "tiny_dispatch": None,
    }

    for n in (2048, 4096):
        for dtype in (torch.bfloat16, torch.float32):
            for dev in ("xpu", "cpu"):
                print(f"matmul n={n} {str(dtype).replace('torch.','')} {dev} ...", flush=True)
                r = bench_matmul(dev, dtype, n)
                result["matmul"].append(r)
                if "error" in r:
                    print("  ERROR:", r["error"])
                else:
                    print(f"  median {r['median_ms']:.2f} ms | {r['tflops_median']:.3f} TFLOPS")

    for n in (128, 512):
        for dtype in (torch.bfloat16, torch.float32):
            for dev in ("xpu", "cpu"):
                print(f"small matmul n={n} {str(dtype).replace('torch.','')} {dev} ...", flush=True)
                r = bench_matmul(dev, dtype, n)
                result["small_matmul"].append(r)
                if "error" in r:
                    print("  ERROR:", r["error"])
                else:
                    print(f"  median {r['median_us']:.2f} us | {r['tflops_median']:.3f} TFLOPS")

    for dtype in (torch.bfloat16, torch.float32):
        for dev in ("xpu", "cpu"):
            print(f"gelu 1M {str(dtype).replace('torch.','')} {dev} ...", flush=True)
            r = bench_gelu(dev, dtype)
            result["gelu"].append(r)
            if "error" in r:
                print("  ERROR:", r["error"])
            else:
                print(f"  median {r['median_us']:.2f} us | {r['melem_per_s_median']:.1f} Melem/s")

    result["sync_floor"] = bench_sync_floor()
    print(f"xpu empty sync median: {result['sync_floor']['median_us']:.2f} us")
    result["tiny_dispatch"] = bench_tiny_dispatch()
    print(f"xpu tiny dispatch median: {result['tiny_dispatch']['median_us']:.2f} us")

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"wrote {OUT_JSON}")


if __name__ == "__main__":
    main()
