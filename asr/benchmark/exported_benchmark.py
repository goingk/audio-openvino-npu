"""Benchmark the exported graph through a separately obtained ONNX runner.

Set QWEN_ONNX_RUNNER to the directory containing infer_qwen3_asr.py from
https://github.com/Wasser1462/Qwen3-ASR-onnx. The runner remains external.
"""
import argparse
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
sys.path.insert(0, os.environ["QWEN_ONNX_RUNNER"])

import numpy as np
import onnx
import onnxruntime as ort
import openvino as ov
import infer_qwen3_asr as runner

root = Path(__file__).resolve().parent.parent
model_dir = root / "models" / "Qwen3-ASR-0.6B"
graphs = root / "benchmark" / "onnx-export"
parser = argparse.ArgumentParser()
parser.add_argument("backend", choices=["onnxruntime", "openvino"])
parser.add_argument("--device", default="CPU")
args = parser.parse_args()


class OpenVINOSession:
    def __init__(self, core, path, device):
        metadata = onnx.load(str(path), load_external_data=False)
        self.inputs = []
        for node in metadata.graph.input:
            shape = [d.dim_value if d.HasField("dim_value") else None
                     for d in node.type.tensor_type.shape.dim]
            self.inputs.append(SimpleNamespace(name=node.name, shape=shape))
        self.outputs = [SimpleNamespace(name=node.name) for node in metadata.graph.output]
        self.compiled = core.compile_model(core.read_model(str(path)), device)

    def get_inputs(self):
        return self.inputs

    def get_outputs(self):
        return self.outputs

    def run(self, names, feed):
        result = self.compiled(feed)
        values = {item.name: result[self.compiled.output(i)]
                  for i, item in enumerate(self.outputs)}
        return [values[name] for name in names]


runner._register_qwen3_asr()
start = perf_counter()
tok = runner._load_tokenizer(str(model_dir))
proc = runner._load_processor(str(model_dir))
_, audio_token_id = runner._resolve_audio_token_and_id(tok, proc)
if args.backend == "onnxruntime":
    sessions = [runner._make_sess(str(graphs / name), device="cpu")
                for name in ("encoder.onnx", "decoder.onnx", "conv_frontend.onnx")]
else:
    core = ov.Core()
    sessions = [OpenVINOSession(core, graphs / name, args.device)
                for name in ("encoder.onnx", "decoder.onnx", "conv_frontend.onnx")]
load_seconds = perf_counter() - start
print(f"Backend loaded in {load_seconds:.3f}s", flush=True)

wav_path = str(root / "benchmark" / "sample.wav")
wav = runner._load_audio_any(wav_path)
duration = len(wav) / 16000
options = SimpleNamespace(max_total_len=512, max_new_tokens=128, chunk_size=100, debug=False)
original_prompt = runner._build_text_prompt
runner._build_text_prompt = lambda processor, context, _language: original_prompt(processor, context, "Chinese")
times = []
texts = []
for index in range(4):
    start = perf_counter()
    captured = io.StringIO()
    with redirect_stdout(captured):
        runner._infer_one(options, tok, proc, *sessions, audio_token_id,
                          [wav_path], [wav], [""])
    elapsed = perf_counter() - start
    output = captured.getvalue().strip()
    print(output, flush=True)
    print(f"TOTAL run {index}: {elapsed:.3f}s", flush=True)
    if index:
        times.append(elapsed)
        texts.append(output.splitlines()[0])
report = {"backend": args.backend, "device": args.device, "precision": "float32",
          "audio_seconds": duration, "model_load_seconds": load_seconds,
          "warmup_runs": 1, "seconds": times,
          "median_seconds": float(np.median(times)),
          "median_rtf": float(np.median(times) / duration),
          "texts": texts,
          "onnxruntime_version": ort.__version__, "openvino_version": ov.__version__}
(root / "benchmark" / f"{args.backend}_{args.device.lower()}_result.json").write_text(
    json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
