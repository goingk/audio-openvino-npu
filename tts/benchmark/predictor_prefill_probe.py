"""Isolated one-token versus two-token static Predictor prefill probe.

This uses the previously dumped, already transformed Predictor graph.  It is
not an end-to-end benchmark: inputs are seeded synthetic embeddings.  Besides
the two output logits it checks every present KV and the next decode step.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import openvino as ov

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "runs/tts-npu-20261114/validate/predictor_static_dump.xml"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def values(result):
    return {port.get_any_name(): value.copy() for port, value in result.items()}


def comparison(a, b):
    delta = np.abs(a.astype(np.float64) - b.astype(np.float64))
    av, bv = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    denom = float(np.linalg.norm(av) * np.linalg.norm(bv))
    return {
        "shape": list(a.shape),
        "finite": bool(np.isfinite(a).all() and np.isfinite(b).all()),
        "max_abs": float(delta.max()),
        "mean_abs": float(delta.mean()),
        "cosine": float(np.dot(av, bv) / denom) if denom else None,
        "allclose_1e-3": bool(np.allclose(a, b, rtol=1e-3, atol=1e-3)),
    }


def request_inputs(embeds, n, kv):
    attn = np.full((1, 1, n, 16 + n), -np.inf, np.float32)
    for i in range(n):
        attn[0, 0, i, :len(kv[0][0])] = 0
        attn[0, 0, i, 16:16 + i + 1] = 0
    inputs = {
        "inputs_embeds": np.ascontiguousarray(embeds, dtype=np.float32),
        "attention_mask": attn,
        "position_ids": np.arange(len(kv[0][0]), len(kv[0][0]) + n, dtype=np.int64)[None, :],
        "step": np.array([0], np.int64),
    }
    for layer, (keys, vals) in enumerate(kv):
        for kind, rows in (("key", keys), ("value", vals)):
            arr = np.zeros((1, 8, 16, 128), np.float32)
            for i, row in enumerate(rows):
                arr[:, :, i:i + 1, :] = row
            inputs[f"past_key_values.{layer}.{kind}"] = arr
    return inputs


def new_kv(outputs, count):
    result = []
    for layer in range(5):
        pair = []
        for kind in ("key", "value"):
            arr = outputs[f"present.{layer}.{kind}"]
            pair.append([arr[:, :, -count + j:-count + j + 1, :].copy()
                         if j < count - 1 else arr[:, :, -1:, :].copy()
                         for j in range(count)])
        result.append(pair)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["CPU", "GPU", "NPU"], required=True)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("samples must be positive")
    core = ov.Core()
    baseline = core.read_model(MODEL)
    candidate = baseline.clone()
    candidate.reshape({"inputs_embeds": [1, 2, 1024],
                       "attention_mask": [1, 1, 2, 18],
                       "position_ids": [1, 2]})
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    properties = {"CACHE_DIR": str(args.cache_dir), "PERFORMANCE_HINT": "LATENCY"}
    if args.device == "CPU":
        properties["INFERENCE_PRECISION_HINT"] = "f32"
    models = []
    load = []
    for model in (baseline, candidate):
        start = time.perf_counter()
        compiled = core.compile_model(model, args.device, properties)
        models.append(compiled)
        load.append(time.perf_counter() - start)
    ref, fused = (m.create_infer_request() for m in models)
    rng = np.random.default_rng(1234)
    records = []
    for idx in range(args.samples):
        embeddings = rng.standard_normal((1, 3, 1024), dtype=np.float32)
        empty = [[[], []] for _ in range(5)]
        start = time.perf_counter()
        first = values(ref.infer(request_inputs(embeddings[:, :1], 1, empty)))
        first_kv = new_kv(first, 1)
        second = values(ref.infer(request_inputs(embeddings[:, 1:2], 1, first_kv)))
        old_ms = (time.perf_counter() - start) * 1000
        second_kv = new_kv(second, 1)
        baseline_kv = [[first_kv[i][j] + second_kv[i][j] for j in range(2)] for i in range(5)]
        start = time.perf_counter()
        pair = values(fused.infer(request_inputs(embeddings[:, :2], 2, empty)))
        new_ms = (time.perf_counter() - start) * 1000
        pair_kv = new_kv(pair, 2)
        checks = {"first_logits": comparison(first["logits"], pair["logits"][:, :1]),
                  "second_logits": comparison(second["logits"], pair["logits"][:, 1:2])}
        for i in range(5):
            for j, kind in enumerate(("key", "value")):
                for t in range(2):
                    checks[f"kv_{i}_{kind}_{t}"] = comparison(baseline_kv[i][j][t], pair_kv[i][j][t])
        old_next = values(ref.infer(request_inputs(embeddings[:, 2:], 1, baseline_kv)))
        new_next = values(ref.infer(request_inputs(embeddings[:, 2:], 1, pair_kv)))
        checks["next_logits"] = comparison(old_next["logits"], new_next["logits"])
        for i in range(5):
            for kind in ("key", "value"):
                name = f"present.{i}.{kind}"
                checks[f"next_{i}_{kind}"] = comparison(old_next[name], new_next[name])
        records.append({"index": idx, "two_one_token_ms": old_ms, "one_two_token_ms": new_ms,
                        "same_top1": bool(np.argmax(second["logits"]) == np.argmax(pair["logits"][:, 1:2])),
                        "checks": checks})
        print(f"{args.device} sample {idx + 1}/{args.samples}: old {old_ms:.2f}ms new {new_ms:.2f}ms", flush=True)
    report = {"kind": "predictor_synthetic_prefill_probe", "device": args.device,
              "model": str(MODEL), "model_sha256": digest(MODEL),
              "weights_sha256": digest(MODEL.with_suffix('.bin')),
              "openvino_version": ov.__version__, "seed": 1234,
              "compile_seconds_one_two": load,
              "execution_devices": [m.get_property("EXECUTION_DEVICES") for m in models],
              "note": "synthetic embeddings; sample 0 includes first-inference warmup; timing includes host tensor setup and copies",
              "samples": records}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(args.out)


if __name__ == "__main__":
    main()
