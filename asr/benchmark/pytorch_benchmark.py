"""Time Qwen3-ASR on CPU using the same preloaded audio for every run."""
import json
import os
from pathlib import Path
from time import perf_counter

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from qwen_asr import Qwen3ASRModel

root = Path(__file__).resolve().parent.parent
audio, sample_rate = sf.read(root / "benchmark" / "sample.wav", dtype="float32")
if audio.ndim > 1:
    audio = audio.mean(axis=1)
audio = resample_poly(audio, 16000, sample_rate).astype(np.float32)
duration = len(audio) / 16000

start = perf_counter()
model = Qwen3ASRModel.from_pretrained(
    str(root / "models" / "Qwen3-ASR-0.6B"),
    dtype=torch.float32,
    device_map="cpu",
    max_new_tokens=128,
)
load_seconds = perf_counter() - start
print(f"Loaded in {load_seconds:.3f}s; audio {duration:.3f}s", flush=True)
times = []
texts = []
for index in range(4):
    start = perf_counter()
    result = model.transcribe(audio=(audio, 16000), language="Chinese")
    elapsed = perf_counter() - start
    print(f"Run {index}: {elapsed:.3f}s: {result[0].text}", flush=True)
    if index:
        times.append(elapsed)
        texts.append(result[0].text)
report = {
    "backend": "PyTorch", "device": "CPU", "precision": "float32",
    "audio_seconds": duration, "model_load_seconds": load_seconds,
    "warmup_runs": 1, "seconds": times,
    "median_seconds": float(np.median(times)),
    "median_rtf": float(np.median(times) / duration),
    "texts": texts, "torch_threads": torch.get_num_threads(),
}
(root / "benchmark" / "pytorch_result.json").write_text(
    json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
