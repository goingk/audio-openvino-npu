"""Frozen holdout validation for a selected native streaming TTS candidate.

Original GPU control audio and newly generated candidate audio are transcribed
with the same ASR model and each sentence's language. The streaming codec
callbacks are captured and decoded in full on CPU for an actual same-frame
comparison; a second stochastic generation is not used as the reference.
"""
from __future__ import annotations

import argparse
from collections import Counter
import dataclasses
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import re
import string
import subprocess
import sys
import time
import traceback
import unicodedata
from typing import Any

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / "runs" / "tts-npu-20261114"
FROZEN_SENTENCES = RUN / "validate" / "final_sentences.json"
FROZEN_DIR = RUN / "validate" / "final-F-20261115"
FROZEN_MANIFEST = RUN / "validate" / "frozen_manifest.json"
FROZEN_MANIFEST_ANCHOR = ROOT / "runs" / "tts-stream-20261115" / "quality" / "frozen_manifest.anchor.json"
FROZEN_MANIFEST_SHA256 = "47800b0dd1a478a28613cf6068d2889505c803750d141f0ff5e39b496504a26b"
MODEL_DIR = ROOT / "models" / "Qwen3-TTS-12Hz-0.6B-Base-ov"


def frozen_manifest_paths(asr_model_dir: Path, reference_wav: Path) -> list[Path]:
    paths = [
        FROZEN_SENTENCES,
        FROZEN_DIR / "pairs.json",
        FROZEN_DIR / "paired_transcripts.json",
        FROZEN_DIR / "quality.json",
        FROZEN_DIR / "transcripts.json",
        ROOT / "assets" / "reference.json",
        reference_wav,
    ]
    paths += sorted(FROZEN_DIR.glob("F_*.wav"))
    paths += sorted(FROZEN_DIR.glob("G_*.wav"))
    paths += [p for p in sorted(MODEL_DIR.rglob("*")) if p.is_file()]
    paths += [p for p in sorted(asr_model_dir.rglob("*")) if p.is_file()]
    return paths


def build_frozen_manifest(asr_model_dir: Path, reference_wav: Path) -> dict[str, Any]:
    files = {}
    for path in frozen_manifest_paths(asr_model_dir, reference_wav):
        resolved = path.resolve()
        files[str(resolved)] = {"sha256": sha256(resolved), "bytes": resolved.stat().st_size}
    return {
        "kind": "frozen_streaming_validation_manifest",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "files": files,
    }


def frozen_manifest_anchor_path(manifest_path: Path) -> Path:
    if manifest_path.resolve() == FROZEN_MANIFEST.resolve():
        return FROZEN_MANIFEST_ANCHOR
    return manifest_path.with_name(manifest_path.name + ".anchor.json")


def write_frozen_manifest_anchor(manifest_path: Path, anchor_path: Path) -> dict[str, Any]:
    data = {
        "kind": "frozen_streaming_validation_manifest_anchor",
        "algorithm": "sha256",
        "manifest": manifest_path.name,
        "sha256": sha256(manifest_path),
        "bytes": manifest_path.stat().st_size,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    anchor_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = anchor_path.with_name(anchor_path.name + ".tmp")
    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(anchor_path)
    return data


def verify_frozen_manifest(manifest_path: Path,
                           *, anchor_path: Path | None = None,
                           expected_paths: list[Path] | None = None,
                           expected_sha256: str | None = None) -> dict[str, Any]:
    if not manifest_path.is_file():
        raise ValidationError(
            f"frozen manifest not found: {manifest_path}; create it once with "
            "runs/tts-stream-20261115/quality/write_frozen_manifest.py")
    anchor_path = Path(anchor_path or frozen_manifest_anchor_path(manifest_path))
    if not anchor_path.is_file():
        raise ValidationError(
            f"frozen manifest anchor not found: {anchor_path}; the manifest must "
            "be frozen before validation")
    anchor = read_json(anchor_path)
    if (anchor.get("kind") != "frozen_streaming_validation_manifest_anchor"
            or anchor.get("algorithm") != "sha256"
            or anchor.get("manifest") != manifest_path.name
            or not isinstance(anchor.get("sha256"), str)):
        raise ValidationError(f"invalid frozen manifest anchor: {anchor_path}")
    manifest_sha256 = sha256(manifest_path)
    if expected_sha256 is not None:
        if not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
            raise ValidationError("expected frozen manifest SHA-256 is malformed")
        if manifest_sha256 != expected_sha256:
            raise ValidationError(
                "frozen manifest differs from the SHA-256 frozen in the validator: "
                f"expected={expected_sha256} actual={manifest_sha256}")
    if (manifest_sha256 != anchor["sha256"]
            or manifest_path.stat().st_size != anchor.get("bytes")):
        raise ValidationError(
            f"frozen manifest differs from its pre-validation anchor: {manifest_path}")
    data = read_json(manifest_path)
    if data.get("kind") != "frozen_streaming_validation_manifest" or not isinstance(data.get("files"), dict):
        raise ValidationError(f"invalid frozen manifest: {manifest_path}")
    if not isinstance(data.get("created_utc"), str) or not data["created_utc"]:
        raise ValidationError(f"frozen manifest has no creation timestamp: {manifest_path}")
    if expected_paths is not None:
        expected = {str(path.resolve()) for path in expected_paths}
        listed = set(data["files"])
        if expected != listed:
            raise ValidationError(
                "frozen manifest file set differs from the current holdout: "
                f"missing={sorted(expected - listed)[:3]}"
                f" unexpected={sorted(listed - expected)[:3]}")
    mismatches, missing = [], []
    for name, expected in sorted(data["files"].items()):
        path = Path(name)
        if not path.is_file():
            missing.append(name)
            continue
        if sha256(path) != expected.get("sha256") or path.stat().st_size != expected.get("bytes"):
            mismatches.append(name)
    if missing or mismatches:
        raise ValidationError(
            "frozen manifest verification failed: "
            f"missing={missing[:3]} mismatched={mismatches[:3]}"
            f" (missing={len(missing)}, mismatched={len(mismatches)})")
    if sha256(manifest_path) != manifest_sha256:
        raise ValidationError(f"frozen manifest changed during verification: {manifest_path}")
    return {
        "path": str(manifest_path.resolve()),
        "sha256": manifest_sha256,
        "anchor_path": str(anchor_path.resolve()),
        "anchor_sha256": sha256(anchor_path),
        "files": len(data["files"]),
    }
FRAME_SAMPLES = 1920
SAMPLE_RATE = 24000
CODE_GROUPS = 16
SEED = 1234
MAX_NEW_TOKENS = 256
VOICE_DROP_LIMIT = 0.05
SAFE_ID = re.compile(r"^[A-Za-z0-9_.+-]+$")

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmark"))
import synthesize_ov as sov
import streaming_bench as bench


class ValidationError(RuntimeError):
    pass


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def index_by_id(items: Any, label: str) -> dict[str, dict[str, Any]]:
    if not isinstance(items, list) or not items:
        raise ValidationError(f"{label} must be a non-empty list")
    result = {}
    for entry in items:
        if not isinstance(entry, dict):
            raise ValidationError(f"{label} contains a non-object entry")
        item_id = entry.get("id")
        if not isinstance(item_id, str) or not SAFE_ID.fullmatch(item_id):
            raise ValidationError(f"{label} has unsafe or missing id: {item_id!r}")
        if item_id in result:
            raise ValidationError(f"{label} has duplicate id: {item_id}")
        result[item_id] = entry
    return result


def resolve_input_path(value: str, base: Path) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"invalid input path: {value!r}")
    path = Path(value).expanduser()
    return (path if path.is_absolute() else base / path).resolve()


def load_frozen(sentences_path: Path = FROZEN_SENTENCES,
                baseline_dir: Path = FROZEN_DIR) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    pairs_path = baseline_dir / "pairs.json"
    paired_path = baseline_dir / "paired_transcripts.json"
    asr_path = baseline_dir / "transcripts.json"
    quality_path = baseline_dir / "quality.json"
    sentences = read_json(sentences_path)
    sentence_map = index_by_id(sentences, "frozen sentences")
    controls = index_by_id(read_json(pairs_path), "frozen control pairs")
    paired = index_by_id(read_json(paired_path), "frozen paired transcripts")
    if set(sentence_map) != set(controls) or set(sentence_map) != set(paired):
        raise ValidationError("frozen sentence, control and transcript IDs do not match")
    legacy_asr = read_json(asr_path)
    if not isinstance(legacy_asr, dict) or str(legacy_asr.get("device", "")).upper() != "GPU":
        raise ValidationError("frozen control ASR provenance must identify the GPU")
    if not isinstance(legacy_asr.get("model_dir"), str):
        raise ValidationError("frozen ASR model path is missing")
    legacy_results = {}
    for item in legacy_asr.get("results", []):
        if isinstance(item, dict) and isinstance(item.get("path"), str):
            key = str(resolve_input_path(item["path"], asr_path.parent))
            if key in legacy_results:
                raise ValidationError(f"duplicate frozen ASR WAV path: {key}")
            legacy_results[key] = item
    quality = read_json(quality_path)
    if quality.get("thresholds", {}).get("max_voice_cosine_drop") != VOICE_DROP_LIMIT:
        raise ValidationError("frozen voice cosine threshold is not the expected 0.05")
    model_dir = quality.get("inputs", {}).get("model_dir")
    if not isinstance(model_dir, str) or not model_dir:
        raise ValidationError("frozen speaker model path is missing")
    frozen = []
    for sentence in sentences:
        item_id = sentence["id"]
        text, language = sentence.get("text"), sentence.get("language")
        if not isinstance(text, str) or not text or language not in ("Chinese", "English"):
            raise ValidationError(f"{item_id}: invalid text or language")
        control = controls[item_id]
        if control.get("text") != text or control.get("language") != language:
            raise ValidationError(f"{item_id}: frozen control text/language mismatch")
        control_path = resolve_input_path(control.get("control_wav"), pairs_path.parent)
        if not control_path.is_file():
            raise ValidationError(f"{item_id}: missing GPU control WAV {control_path}")
        legacy = legacy_results.get(str(control_path))
        original_text = paired[item_id].get("control_text")
        if not legacy or not isinstance(original_text, str) or legacy.get("transcript") != original_text:
            raise ValidationError(f"{item_id}: frozen control transcript provenance mismatch")
        frozen.append({
            "id": item_id, "text": text, "language": language,
            "control_wav": str(control_path), "control_wav_sha256": sha256(control_path),
            "legacy_control_transcript": original_text,
            "legacy_asr_language": legacy.get("language"),
        })
    meta = {
        "sentences": str(sentences_path.resolve()), "sentences_sha256": sha256(sentences_path),
        "pairs": str(pairs_path.resolve()), "pairs_sha256": sha256(pairs_path),
        "paired_transcripts": str(paired_path.resolve()), "paired_transcripts_sha256": sha256(paired_path),
        "legacy_asr": str(asr_path.resolve()), "legacy_asr_sha256": sha256(asr_path),
        "legacy_quality": str(quality_path.resolve()), "legacy_quality_sha256": sha256(quality_path),
        "asr_model_dir": legacy_asr["model_dir"], "asr_device": legacy_asr["device"],
        "legacy_asr_genai_version": legacy_asr.get("genai_version"),
        "speaker_model_dir": model_dir,
    }
    return frozen, meta


def normalize_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return "".join(ch for ch in normalized if not ch.isspace()
                   and ch not in string.punctuation
                   and not unicodedata.category(ch).startswith("P"))


def alignment(reference: str, hypothesis: str) -> dict[str, Any]:
    """One deterministic minimum-edit character alignment, with positions."""
    if not reference:
        raise ValidationError("CER reference is empty after normalization")
    n, m = len(reference), len(hypothesis)
    costs = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        costs[i][0] = i
    for j in range(m + 1):
        costs[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            costs[i][j] = min(costs[i - 1][j - 1] + (reference[i - 1] != hypothesis[j - 1]),
                              costs[i - 1][j] + 1, costs[i][j - 1] + 1)
    edits = []
    i, j = n, m
    while i or j:
        if i and j and reference[i - 1] == hypothesis[j - 1] and costs[i][j] == costs[i - 1][j - 1]:
            i -= 1
            j -= 1
        elif i and j and costs[i][j] == costs[i - 1][j - 1] + 1:
            edits.append({"op": "substitution", "reference_index": i - 1,
                          "reference": reference[i - 1], "hypothesis": hypothesis[j - 1]})
            i -= 1
            j -= 1
        elif i and costs[i][j] == costs[i - 1][j] + 1:
            edits.append({"op": "deletion", "reference_index": i - 1,
                          "reference": reference[i - 1], "hypothesis": ""})
            i -= 1
        else:
            edits.append({"op": "insertion", "reference_index": i,
                          "reference": "", "hypothesis": hypothesis[j - 1]})
            j -= 1
    edits.reverse()
    return {"reference": reference, "hypothesis": hypothesis,
            "edit_distance": costs[n][m], "reference_characters": n,
            "cer": costs[n][m] / n, "edits": edits}


def new_edit_events(control: dict[str, Any], candidate: dict[str, Any], op: str) -> list[dict[str, Any]]:
    def key(item: dict[str, Any]) -> tuple[Any, ...]:
        return item["reference_index"], item["reference"], item["hypothesis"]
    old = Counter(key(item) for item in control["edits"] if item["op"] == op)
    new = Counter(key(item) for item in candidate["edits"] if item["op"] == op)
    return [{"reference_index": k[0], "reference": k[1], "hypothesis": k[2], "count": count}
            for k, count in sorted((new - old).items())]


def compare_transcripts(text: str, control: str, candidate: str) -> dict[str, Any]:
    expected, control_norm, candidate_norm = map(normalize_text, (text, control, candidate))
    control_alignment = alignment(expected, control_norm)
    candidate_alignment = alignment(expected, candidate_norm)
    deletions = new_edit_events(control_alignment, candidate_alignment, "deletion")
    insertions = new_edit_events(control_alignment, candidate_alignment, "insertion")
    return {
        "control_vs_text": control_alignment, "candidate_vs_text": candidate_alignment,
        "candidate_vs_control": alignment(control_norm, candidate_norm) if control_norm else None,
        "new_deletions": deletions, "new_insertions": insertions,
        "interpretation": "ASR-derived alignment; insertions include additions and repetitions and require listening review",
    }


class Capture:
    def __init__(self, as_codes: Any):
        self.as_codes = as_codes
        self.code_batches: list[np.ndarray] = []
        self.decode_calls: list[dict[str, np.ndarray]] = []

    def reset(self) -> None:
        self.code_batches.clear()
        self.decode_calls.clear()

    def generated(self) -> np.ndarray:
        return (np.concatenate(self.code_batches, axis=0) if self.code_batches
                else np.empty((0, CODE_GROUPS), dtype=np.int64))


class RecordingPipeline:
    def __init__(self, inner: Any, capture: Capture):
        self._inner, self._capture = inner, capture

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def generate_codec_stream(self, text: str, speaker: Any, config: Any,
                              callback: Any, chunk_frames: int) -> Any:
        def recording_callback(tensor: Any) -> Any:
            self._capture.code_batches.append(self._capture.as_codes(tensor))
            return callback(tensor)
        return self._inner.generate_codec_stream(text, speaker, config, recording_callback, chunk_frames)


class RecordingDecoder:
    def __init__(self, inner: Any, capture: Capture):
        self._inner, self._capture = inner, capture

    def decode(self, prefix: np.ndarray, target: np.ndarray, right_context: np.ndarray) -> Any:
        self._capture.decode_calls.append({
            "prefix": np.array(prefix, dtype=np.int64, copy=True),
            "target": np.array(target, dtype=np.int64, copy=True),
            "right_context": np.array(right_context, dtype=np.int64, copy=True),
        })
        return self._inner.decode(prefix, target, right_context)


def install_capture(tts: Any, as_codes: Any) -> Capture:
    if not callable(getattr(tts._pipe, "generate_codec_stream", None)):
        raise ValidationError("candidate pipeline has no native generate_codec_stream")
    ensure = getattr(tts, "_ensure_decoder", None)
    if not callable(ensure):
        raise ValidationError("StreamingTTS has no decoder hook for codec evidence")
    capture = Capture(as_codes)
    tts._pipe = RecordingPipeline(tts._pipe, capture)

    def ensure_recorded(*args: Any, **kwargs: Any) -> RecordingDecoder:
        return RecordingDecoder(ensure(*args, **kwargs), capture)

    tts._ensure_decoder = ensure_recorded
    return capture


class FullDecoder:
    """Dynamic CPU decoder using precisely the captured reference and stream codes."""
    def __init__(self, model_dir: Path, cache_dir: Path):
        import openvino as ov
        self.ov = ov
        self.core = ov.Core()
        model = self.core.read_model(model_dir / "openvino_codec_decoder.xml")
        cache_dir.mkdir(parents=True, exist_ok=True)
        self.request = self.core.compile_model(
            model, "CPU", {"CACHE_DIR": str(cache_dir)}).create_infer_request()

    def decode(self, reference: np.ndarray, generated: np.ndarray) -> np.ndarray:
        codes = np.concatenate((reference, generated), axis=0)
        packed = np.ascontiguousarray(codes.T[None, :, :], dtype=np.int64)
        result = self.request.infer({"audio_codes": self.ov.Tensor(packed)})
        value = result["waveform"]
        if not isinstance(value, np.ndarray):
            value = getattr(value, "data", value)
        return np.array(value, dtype=np.float32, copy=True).reshape(-1)


def json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else repr(value)
    if isinstance(value, BaseException):
        return {"type": type(value).__name__, "message": str(value)}
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return json_safe(dataclasses.asdict(value))
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return repr(value)


def outcome_dict(outcome: Any) -> dict[str, Any]:
    if dataclasses.is_dataclass(outcome) and not isinstance(outcome, type):
        return json_safe(dataclasses.asdict(outcome))
    if hasattr(outcome, "__dict__"):
        return json_safe(dict(vars(outcome)))
    fields = ("stop_reason", "generated_frames", "emitted_samples", "decoded_chunks",
              "cancelled", "status", "error", "error_message", "error_stage", "error_type",
              "acknowledged_samples")
    return json_safe({name: getattr(outcome, name) for name in fields if hasattr(outcome, name)})


def exception_dict(exc: Exception) -> dict[str, Any]:
    result = {"type": type(exc).__name__, "message": str(exc),
              "traceback": "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))}
    for name in ("stage", "emitted_samples", "acknowledged_samples", "generated_frames"):
        if hasattr(exc, name):
            result[name] = getattr(exc, name)
    return result


def stream_checks(reference: np.ndarray, generated: np.ndarray,
                  calls: list[dict[str, np.ndarray]], blocks: list[np.ndarray],
                  outcome: Any, full_raw: np.ndarray, left: int, right: int,
                  seam_max_excess: float | None) -> dict[str, Any]:
    failures: list[str] = []
    pending: list[str] = []
    samples = np.concatenate(blocks) if blocks else np.empty(0, np.float32)
    expected = len(generated) * FRAME_SAMPLES
    reported_frames = int(getattr(outcome, "generated_frames", -1))
    reported_samples = int(getattr(outcome, "emitted_samples", -1))
    if str(getattr(outcome, "stop_reason", "")) != "eos":
        failures.append(f"stop_reason={getattr(outcome, 'stop_reason', None)!r}; only eos is complete")
    if bool(getattr(outcome, "cancelled", False)):
        failures.append("request was cancelled")
    if reference.ndim != 2 or reference.shape[1] != CODE_GROUPS or not len(reference):
        failures.append("reference codec frames are empty or have an invalid shape")
    if not len(generated):
        failures.append("no generated codec frames")
    if len(generated) != reported_frames:
        failures.append(f"native callback frames {len(generated)} != reported {reported_frames}")
    if len(samples) != expected or reported_samples != len(samples):
        failures.append(f"sample count {len(samples)}, reported {reported_samples}, expected {expected}")
    if not blocks or len(calls) != len(blocks) or int(getattr(outcome, "decoded_chunks", -1)) != len(blocks):
        failures.append("decoder call, PCM callback and reported chunk counts differ")
    if not np.isfinite(samples).all():
        failures.append("stream PCM contains non-finite samples")
    cursor = 0
    for index, call in enumerate(calls):
        target, prefix, lookahead = call["target"], call["prefix"], call["right_context"]
        count = len(target)
        history = np.concatenate((reference, generated[:cursor]), axis=0)
        expected_prefix = history if index == 0 else history[-left:]
        if not np.array_equal(prefix, expected_prefix):
            failures.append(f"decoder chunk {index}: reference/history prefix differs")
        if not np.array_equal(target, generated[cursor:cursor + count]):
            failures.append(f"decoder chunk {index}: target frames missing, repeated or reordered")
        if not np.array_equal(lookahead, generated[cursor + count:cursor + count + right]):
            failures.append(f"decoder chunk {index}: right-context frames differ")
        if index < len(blocks) and len(blocks[index]) != count * FRAME_SAMPLES:
            failures.append(f"decoder chunk {index}: PCM length does not match target frames")
        cursor += count
    if cursor != len(generated):
        failures.append(f"decoder covered {cursor} of {len(generated)} generated frames")
    expected_raw = (len(reference) + len(generated)) * FRAME_SAMPLES
    if len(full_raw) != expected_raw:
        failures.append(f"full decode returned {len(full_raw)} samples, expected {expected_raw}")
    begin = len(reference) * FRAME_SAMPLES
    full = full_raw[begin:begin + expected]
    if len(full) != len(samples) or not np.isfinite(full).all():
        failures.append("trimmed full decode has invalid length or non-finite samples")
    seams = []
    if len(full) == len(samples) and len(samples) and np.isfinite(samples).all() and np.isfinite(full).all():
        delta = samples.astype(np.float64) - full.astype(np.float64)
        for position in np.cumsum([len(block) for block in blocks], dtype=np.int64)[:-1]:
            position = int(position)
            if position <= 0 or position >= len(samples):
                failures.append(f"invalid PCM seam position {position}")
                continue
            stream_jump = abs(float(samples[position]) - float(samples[position - 1]))
            full_jump = abs(float(full[position]) - float(full[position - 1]))
            excess = max(0.0, stream_jump - full_jump)
            lo, hi = max(0, position - 480), min(len(samples), position + 480)
            seams.append({"sample": position, "stream_jump": stream_jump, "full_jump": full_jump,
                          "jump_excess": excess,
                          "window_rms_difference": float(np.sqrt(np.mean(delta[lo:hi] ** 2)))})
        first_n = len(blocks[0]) if blocks else 0
        first_rms = float(np.sqrt(np.mean(delta[:first_n] ** 2))) if first_n else None
        rms = float(np.sqrt(np.mean(delta ** 2)))
        max_abs = float(np.max(np.abs(delta)))
    else:
        first_rms = rms = max_abs = None
    if seams:
        if seam_max_excess is None:
            pending.append("No frozen numeric seam threshold exists; review the recorded seams and paired WAVs.")
        elif any(item["jump_excess"] > seam_max_excess for item in seams):
            failures.append(f"seam jump excess exceeds configured limit {seam_max_excess}")
    return {
        "failures": failures, "pending_review": pending, "reference_frames": len(reference),
        "generated_frames": len(generated), "reported_frames": reported_frames,
        "stream_samples": len(samples), "reported_samples": reported_samples,
        "expected_generated_samples": expected, "full_raw_samples": len(full_raw),
        "expected_full_raw_samples": expected_raw, "reference_trim_samples": begin,
        "chunk_samples": [len(block) for block in blocks], "seams": seams,
        "seam_max_excess_limit": seam_max_excess,
        "rms_difference_vs_same_codec_full_decode": rms,
        "max_abs_difference_vs_same_codec_full_decode": max_abs,
        "first_chunk_rms_difference_vs_full_decode": first_rms,
        "full_decode_device": "CPU",
    }


def save_evidence(path: Path, reference: np.ndarray, capture: Capture, blocks: list[np.ndarray],
                  full_raw: np.ndarray) -> None:
    payload = {"reference_codes": reference, "generated_codes": capture.generated(),
               "stream_pcm": np.concatenate(blocks) if blocks else np.empty(0, np.float32),
               "full_decode_raw_pcm": full_raw,
               "chunk_sample_counts": np.array([len(b) for b in blocks], dtype=np.int64)}
    for index, call in enumerate(capture.decode_calls):
        for name, value in call.items():
            payload[f"decode_{index:04d}_{name}"] = value
    np.savez_compressed(path, **payload)


def run_sentence(tts: Any, capture: Capture, codes_array: Any, sentence: dict[str, Any],
                 full_decoder: FullDecoder, out_dir: Path, seam_limit: float | None) -> dict[str, Any]:
    item_id = sentence["id"]
    capture.reset()
    blocks: list[np.ndarray] = []
    reference = np.empty((0, CODE_GROUPS), dtype=np.int64)
    full_raw = np.empty(0, np.float32)
    record: dict[str, Any] = {"id": item_id, "text": sentence["text"], "language": sentence["language"],
                              "status": "failed", "eligible_for_asr": False,
                              "failures": [], "pending_review": []}
    started = time.perf_counter()

    def on_pcm(block: Any) -> bool:
        blocks.append(np.array(block, dtype=np.float32, copy=True).reshape(-1))
        return True

    try:
        outcome = tts.generate_stream(sentence["text"], on_pcm, language=sentence["language"],
                                      seed=SEED, max_new_tokens=MAX_NEW_TOKENS)
        record["outcome"] = outcome_dict(outcome)
        # Current StreamingTTS prepares and caches the voice while owning the
        # request lock.  Read that same cached preparation only after release.
        preparation = tts.prepare_voice()
        reference = codes_array(preparation.ref_codec_ids)
        error_fields = {key: value for key, value in record["outcome"].items()
                        if key.startswith("error") and value not in (None, "", False, [], {})}
        status = str(getattr(outcome, "status", "")).lower()
        if (str(getattr(outcome, "stop_reason", "")) != "eos"
                or bool(getattr(outcome, "cancelled", False))
                or status != "ok" or error_fields):
            record["failures"].append(
                f"stop_reason={getattr(outcome, 'stop_reason', None)!r}, "
                f"status={status!r}, cancelled={bool(getattr(outcome, 'cancelled', False))}, "
                f"errors={error_fields}; only clean eos is complete")
        else:
            full_raw = full_decoder.decode(reference, capture.generated())
            checks = stream_checks(reference, capture.generated(), capture.decode_calls, blocks, outcome, full_raw,
                                   int(tts.left_context_frames), int(tts.right_context_frames), seam_limit)
            record["stream_checks"] = checks
            record["failures"].extend(checks["failures"])
            record["pending_review"].extend(checks["pending_review"])
            # A seam threshold failure is still useful to transcribe, but the
            # overall run remains failed. Structural failures are never
            # treated as a complete sample.
            record["eligible_for_asr"] = not any(
                not reason.startswith("seam jump excess") for reason in checks["failures"])
            if not record["failures"]:
                record["status"] = "ok"
    except Exception as exc:
        record["error"] = exception_dict(exc)
        record["failures"].append(f"{type(exc).__name__}: {exc}")
    finally:
        record["elapsed_seconds"] = time.perf_counter() - started
        record["captured_codec_frames"] = len(capture.generated())
        record["captured_samples"] = sum(len(block) for block in blocks)

        def evidence_failure(artifact: str, exc: Exception) -> None:
            record.setdefault("evidence_errors", []).append({"artifact": artifact, **exception_dict(exc)})
            record["failures"].append(f"{artifact} evidence save failed: {type(exc).__name__}: {exc}")
            record["eligible_for_asr"] = False
            record["status"] = "failed"

        evidence = out_dir / f"stream_{item_id}.npz"
        record.setdefault("evidence_attempts", {})["codec_npz"] = str(evidence.resolve())
        try:
            save_evidence(evidence, reference, capture, blocks, full_raw)
            record["codec_evidence"] = str(evidence.resolve())
            record["codec_evidence_sha256"] = sha256(evidence)
        except Exception as exc:
            evidence_failure("codec NPZ", exc)
        if blocks:
            wav = out_dir / f"stream_{item_id}.wav"
            record["evidence_attempts"]["candidate_wav"] = str(wav.resolve())
            try:
                sf.write(wav, np.concatenate(blocks), SAMPLE_RATE, subtype="FLOAT")
                record["candidate_wav"] = str(wav.resolve())
                record["candidate_wav_sha256"] = sha256(wav)
            except Exception as exc:
                evidence_failure("candidate WAV", exc)
        if len(full_raw):
            begin = len(reference) * FRAME_SAMPLES
            end = begin + len(capture.generated()) * FRAME_SAMPLES
            full_wav = out_dir / f"full_same_codec_{item_id}.wav"
            record["evidence_attempts"]["full_same_codec_wav"] = str(full_wav.resolve())
            try:
                sf.write(full_wav, full_raw[begin:end], SAMPLE_RATE, subtype="FLOAT")
                record["full_same_codec_wav"] = str(full_wav.resolve())
                record["full_same_codec_wav_sha256"] = sha256(full_wav)
            except Exception as exc:
                evidence_failure("same-codec full WAV", exc)
        if record["failures"]:
            record["status"] = "failed"
    return record


def make_asr_inputs(pairs: list[dict[str, Any]]) -> list[dict[str, str]]:
    result = []
    for pair in pairs:
        result.extend([{"path": pair["control_wav"], "language": pair["language"]},
                       {"path": pair["candidate_wav"], "language": pair["language"]}])
    return result


def run_child(command: list[str], out_dir: Path, label: str) -> dict[str, Any]:
    stdout_path, stderr_path = out_dir / f"{label}.stdout.log", out_dir / f"{label}.stderr.log"
    with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open("w", encoding="utf-8") as stderr:
        proc = subprocess.run(command, cwd=str(ROOT), stdout=stdout, stderr=stderr, check=False)
    return {"command": command, "returncode": proc.returncode,
            "stdout": str(stdout_path.resolve()), "stderr": str(stderr_path.resolve())}


def validate_quality(pairs: list[dict[str, Any]], paired: list[dict[str, str]],
                     quality: dict[str, Any], expected_ids: set[str]) -> dict[str, Any]:
    pair_map = index_by_id(pairs, "quality pairs")
    transcript_map = index_by_id(paired, "quality transcripts")
    quality_map = index_by_id(quality.get("pairs"), "quality output pairs")
    failures = []
    if set(pair_map) != expected_ids or set(transcript_map) != expected_ids or set(quality_map) != expected_ids:
        failures.append("quality/ASR results do not cover the entire frozen set")
    results = []
    total_control = total_candidate = total_chars = 0
    total_direct = total_direct_chars = 0
    direct_complete = True
    for item_id, pair in pair_map.items():
        if item_id not in transcript_map or item_id not in quality_map:
            continue
        transcript = transcript_map[item_id]
        compared = compare_transcripts(pair["text"], transcript["control_text"], transcript["candidate_text"])
        control, candidate = compared["control_vs_text"], compared["candidate_vs_text"]
        total_control += control["edit_distance"]
        total_candidate += candidate["edit_distance"]
        total_chars += control["reference_characters"]
        details = quality_map[item_id]
        voice = details.get("speaker", {}).get("drop")
        waveforms = details.get("waveforms", {})
        control_wave, candidate_wave = waveforms.get("control", {}), waveforms.get("candidate", {})
        duration = waveforms.get("duration_comparison")
        direct = compared["candidate_vs_control"]
        if direct is None:
            direct_complete = False
        else:
            total_direct += direct["edit_distance"]
            total_direct_chars += direct["reference_characters"]
        pair_failures = []
        if compared["new_deletions"]:
            pair_failures.append("ASR indicates new deletion(s) vs GPU control")
        if compared["new_insertions"]:
            pair_failures.append("ASR indicates new insertion(s)/repetition(s) vs GPU control")
        if not isinstance(voice, (int, float)) or not math.isfinite(voice) or voice > VOICE_DROP_LIMIT:
            pair_failures.append(f"voice cosine drop {voice!r} exceeds {VOICE_DROP_LIMIT} or is unavailable")
        if not control_wave.get("sanity_all_pass") or not candidate_wave.get("sanity_all_pass"):
            pair_failures.append("control or candidate waveform failed nonempty/finite/RMS checks")
        duration_values = (duration.get("control_seconds"), duration.get("candidate_seconds"),
                           duration.get("candidate_over_control")) if isinstance(duration, dict) else ()
        duration_valid = (len(duration_values) == 3
                          and all(isinstance(value, (int, float)) and math.isfinite(value)
                                  for value in duration_values)
                          and duration_values[0] > 0 and duration_values[1] >= 0)
        if duration_valid:
            expected_ratio = duration_values[1] / duration_values[0]
            duration_valid = math.isclose(duration_values[2], expected_ratio, rel_tol=1e-12, abs_tol=1e-12)
        if not duration_valid:
            pair_failures.append("duration comparison is unavailable or invalid")
        control_clip, candidate_clip = control_wave.get("clipping_ratio"), candidate_wave.get("clipping_ratio")
        if (not isinstance(control_clip, (int, float)) or not isinstance(candidate_clip, (int, float))
                or not math.isfinite(control_clip) or not math.isfinite(candidate_clip)):
            pair_failures.append("clipping ratio is unavailable")
        elif candidate_clip > control_clip:
            pair_failures.append(f"clipping ratio increased: {control_clip} -> {candidate_clip}")
        failures.extend(f"{item_id}: {reason}" for reason in pair_failures)
        results.append({"id": item_id, "transcripts": transcript, "cer_and_alignment": compared,
                        "voice_cosine_drop": voice, "control_clipping_ratio": control_clip,
                        "candidate_clipping_ratio": candidate_clip,
                        "duration_comparison": duration, "failures": pair_failures})
    complete = len(results) == len(expected_ids) and total_chars > 0
    if not complete:
        failures.append("overall CER cannot be accepted without every frozen sentence")
    elif total_candidate > total_control:
        failures.append(f"overall CER worsened: candidate edits {total_candidate} > GPU control edits {total_control}")
    return {
        "pairs": results, "failures": failures,
        "overall_cer": {"reference_characters": total_chars,
                        "control_edits": total_control, "candidate_edits": total_candidate,
                        "control": total_control / total_chars if total_chars else None,
                        "candidate": total_candidate / total_chars if total_chars else None,
                        "pass": complete and total_candidate <= total_control},
        "direct_candidate_vs_control_cer": {
            "reference": "control ASR transcript",
            "reference_characters": total_direct_chars,
            "edit_distance": total_direct,
            "cer": total_direct / total_direct_chars if direct_complete and total_direct_chars else None,
            "complete": complete and direct_complete,
            "diagnostic_only": True,
        },
        "cer_definition": "both ASR transcripts against frozen input text; weighted by reference characters",
        "duration_definition": "candidate duration / GPU control duration; diagnostic only because no frozen tolerance exists",
        "voice_drop_limit": VOICE_DROP_LIMIT,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--candidates-file", type=Path, required=True)
    parser.add_argument("--chunk-frames", type=int, choices=(4, 8), required=True)
    parser.add_argument("--runtime-root", type=Path, required=True,
                        help="directory containing openvino_genai, or the package directory")
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True, help="new or empty output directory")
    parser.add_argument("--seam-max-excess", type=float, default=None,
                        help="maximum excess seam jump over same-codec full decode; omitted means review required")
    parser.add_argument("--frozen-manifest", type=Path, default=FROZEN_MANIFEST,
                        help="pre-frozen SHA-256 manifest of holdout texts, transcripts, control WAVs, references and model assets")
    parser.add_argument("--frozen-anchor", type=Path, default=FROZEN_MANIFEST_ANCHOR,
                        help="independent anchor containing the expected manifest SHA-256")
    return parser


def validate_cli(args: argparse.Namespace) -> None:
    if args.seam_max_excess is not None and (not math.isfinite(args.seam_max_excess) or args.seam_max_excess < 0):
        raise ValidationError("--seam-max-excess must be finite and nonnegative")
    if not SAFE_ID.fullmatch(args.candidate):
        raise ValidationError("candidate name contains unsupported characters")
    package = args.runtime_root.expanduser().resolve()
    if package.name.lower() != "openvino_genai":
        package = package / "openvino_genai"
    if not (package / "__init__.py").is_file():
        raise ValidationError(f"candidate runtime package not found: {package}")


def apply_candidate_env(spec: dict[str, Any]) -> dict[str, str | None]:
    configured = spec.get("env") or {}
    # Ambient experiment switches must not silently change a candidate that
    # did not request them.  The candidate file is the sole source of truth.
    configured_tts_names = {str(name).upper() for name in configured}
    for name in list(os.environ):
        if (name.upper().startswith("OV_GENAI_QWEN_TTS_")
                and name.upper() not in configured_tts_names):
            os.environ.pop(name, None)
    for name, value in configured.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = "1" if value is True else "0" if value is False else str(value)
    names = (set(configured) | {"OV_GENAI_QWEN_TTS_PREDICTOR_PREFILL2"}
             | {name for name in os.environ if name.upper().startswith("OV_GENAI_QWEN_TTS_")})
    return {name: os.environ.get(name) for name in sorted(names)}


def run(args: argparse.Namespace, out_dir: Path, report: dict[str, Any]) -> None:
    validate_cli(args)
    frozen, baseline = load_frozen()
    reference_meta = read_json(ROOT / "assets" / "reference.json")
    ref_wav = resolve_input_path(reference_meta["audio"], ROOT)
    if not ref_wav.is_file():
        raise ValidationError(f"default reference WAV not found: {ref_wav}")
    report["frozen_manifest"] = verify_frozen_manifest(
        Path(args.frozen_manifest),
        anchor_path=Path(args.frozen_anchor),
        expected_paths=frozen_manifest_paths(Path(baseline["asr_model_dir"]), ref_wav),
        expected_sha256=FROZEN_MANIFEST_SHA256,
    )
    specs = read_json(args.candidates_file)
    if not isinstance(specs, dict) or args.candidate not in specs:
        raise ValidationError(f"candidate {args.candidate!r} not found in {args.candidates_file}")
    spec = bench.normalize_spec(args.candidate, specs[args.candidate])
    effective_env = apply_candidate_env(spec)
    spec = dict(spec)
    spec["local_genai"] = False
    constructor_kwargs = dict(spec.get("constructor_kwargs") or {})
    constructor_kwargs["local_genai"] = False
    spec["constructor_kwargs"] = constructor_kwargs
    if spec.get("streaming_constructor") is not None:
        raise ValidationError("explicit streaming_constructor is unsupported by this validation driver")
    report.update({"candidate": args.candidate, "candidate_spec": spec, "effective_env": effective_env,
                   "candidates_file": str(args.candidates_file.resolve()),
                   "candidates_sha256": sha256(args.candidates_file),
                   "baseline": baseline, "frozen_sentences": frozen, "seed": SEED,
                   "max_new_tokens": MAX_NEW_TOKENS, "chunk_frames": args.chunk_frames,
                   "reference_wav": str(ref_wav), "reference_wav_sha256": sha256(ref_wav),
                   "seam_max_excess": args.seam_max_excess,
                   "asr_policy": "retranscribe GPU control and candidate using the same ASR and sentence language"})
    write_json(out_dir / "manifest.json", report)

    if "openvino_genai" in sys.modules:
        raise ValidationError("openvino_genai was imported before selecting the candidate runtime")
    sov.setup_local_genai()
    package = args.runtime_root.expanduser().resolve()
    if package.name.lower() != "openvino_genai":
        package = package / "openvino_genai"
    sys.path.insert(0, str(package.parent))
    genai = importlib.import_module("openvino_genai")
    module_path = Path(genai.__file__).resolve()
    if package not in module_path.parents:
        raise ValidationError(f"loaded wrong GenAI runtime: {module_path}; expected {package}")
    if not hasattr(genai.Text2SpeechPipeline, "generate_codec_stream"):
        raise ValidationError(f"candidate runtime lacks generate_codec_stream: {module_path}")
    streaming_path = ROOT / "streaming_tts.py"
    streaming_hash = sha256(streaming_path)
    streaming = importlib.import_module("streaming_tts")
    if Path(streaming.__file__).resolve() != streaming_path.resolve():
        raise ValidationError(f"loaded wrong StreamingTTS module: {streaming.__file__}")
    if sha256(streaming_path) != streaming_hash:
        raise ValidationError("streaming_tts.py changed while it was imported; retry in a fresh output directory")
    tts, constructor = bench.construct_streaming_tts(
        streaming.StreamingTTS, spec, chunk_frames=args.chunk_frames, cache_dir=args.cache_dir.resolve())
    if int(tts.chunk_frames) != args.chunk_frames:
        raise ValidationError("candidate constructor changed the requested PCM chunk_frames")
    if Path(tts.model_dir).resolve() != Path(baseline["speaker_model_dir"]).resolve():
        raise ValidationError("candidate model directory differs from the frozen GPU control")
    if Path(tts.reference_audio).resolve() != ref_wav or tts.reference_text != reference_meta["text"]:
        raise ValidationError("candidate clone reference differs from the frozen GPU control")
    capture = install_capture(tts, streaming._as_codes)
    full_decoder = FullDecoder(Path(tts.model_dir), args.cache_dir.resolve() / "full-decode-cpu")
    report["runtime"] = {"genai_module": str(module_path),
                         "streaming_module": str(Path(streaming.__file__).resolve()),
                         "streaming_module_sha256": streaming_hash,
                         "constructor": constructor, "full_decode_device": "CPU"}
    dll = package / "openvino_genai.dll"
    if dll.is_file():
        loaded = sov.loaded_binaries()
        dll_key = str(dll.resolve()).replace("\\", "/").casefold()
        if not any(path.replace("\\", "/").casefold() == dll_key for path in loaded):
            raise ValidationError(f"the candidate GenAI DLL is not loaded from {dll}")
        report["runtime"]["genai_dll_sha256"] = sha256(dll)
        report["runtime"]["loaded_binaries"] = loaded
    report["runtime"]["python_extensions_sha256"] = {
        path.name: sha256(path) for path in sorted(package.glob("*.pyd"))}
    write_json(out_dir / "manifest.json", report)

    records = []
    for sentence in frozen:
        record = run_sentence(tts, capture, streaming._codes_array, sentence,
                              full_decoder, out_dir, args.seam_max_excess)
        records.append(record)
        write_json(out_dir / "stream_details.json", {"samples": records})
        print(f"{sentence['id']}: {record['status']} ({record['captured_codec_frames']} frames)", flush=True)
    report["stream_details"] = str((out_dir / "stream_details.json").resolve())
    for record in records:
        report["failures"].extend(f"{record['id']}: {reason}" for reason in record["failures"])
        report["pending_review"].extend(f"{record['id']}: {reason}" for reason in record["pending_review"])
    by_id = {record["id"]: record for record in records}
    pairs = [{"id": sentence["id"], "text": sentence["text"], "language": sentence["language"],
              "control_wav": sentence["control_wav"], "candidate_wav": by_id[sentence["id"]]["candidate_wav"]}
             for sentence in frozen if by_id[sentence["id"]].get("eligible_for_asr", False)]
    write_json(out_dir / "pairs.json", pairs)
    if not pairs:
        report["failures"].append("no complete eos stream is available for ASR/quality evaluation")
        return

    asr_inputs = make_asr_inputs(pairs)
    asr_input_path = out_dir / "asr_inputs.json"
    write_json(asr_input_path, asr_inputs)
    asr_path = out_dir / "transcripts.json"
    command = [sys.executable, "-I", "-B", "-X", "utf8", str(ROOT / "benchmark" / "asr_transcribe.py"),
               "--wavs", str(asr_input_path), "--out", str(asr_path), "--model-dir", baseline["asr_model_dir"],
               "--device", "GPU", "--cache-dir", str(args.cache_dir.resolve() / "asr")]
    report["asr"] = run_child(command, out_dir, "asr")
    if report["asr"]["returncode"] != 0:
        report["failures"].append(f"ASR subprocess exited {report['asr']['returncode']}; see ASR logs")
    if not asr_path.is_file():
        report["failures"].append("ASR report is missing")
        return
    asr_report = read_json(asr_path)
    if str(asr_report.get("device", "")).upper() != "GPU":
        report["failures"].append("ASR report does not identify the required GPU device")
    asr_model = asr_report.get("model_dir")
    if not isinstance(asr_model, str) or Path(asr_model).resolve() != Path(baseline["asr_model_dir"]).resolve():
        report["failures"].append("ASR report model directory differs from the frozen control ASR")
    if (not asr_report.get("genai_version")
            or asr_report.get("genai_version") != baseline.get("legacy_asr_genai_version")):
        report["pending_review"].append("ASR GenAI version differs from the frozen control's original transcription")
    by_wav = {}
    for item in asr_report.get("results", []):
        if isinstance(item, dict) and isinstance(item.get("path"), str):
            key = str(Path(item["path"]).resolve())
            if key in by_wav:
                raise ValidationError(f"duplicate ASR result path: {key}")
            by_wav[key] = item
    paired, eligible_pairs = [], []
    for pair in pairs:
        control = by_wav.get(str(Path(pair["control_wav"]).resolve()), {})
        candidate = by_wav.get(str(Path(pair["candidate_wav"]).resolve()), {})
        if (not isinstance(control.get("transcript"), str) or not isinstance(candidate.get("transcript"), str)
                or control.get("error") or candidate.get("error")
                or control.get("language") != pair["language"] or candidate.get("language") != pair["language"]):
            report["failures"].append(f"{pair['id']}: ASR result missing, failed, or has the wrong language")
            continue
        paired.append({"id": pair["id"], "control_text": control["transcript"],
                       "candidate_text": candidate["transcript"]})
        eligible_pairs.append(pair)
    paired_path, eval_pairs_path = out_dir / "paired_transcripts.json", out_dir / "quality_pairs.json"
    write_json(paired_path, paired)
    write_json(eval_pairs_path, eligible_pairs)
    if not eligible_pairs:
        report["failures"].append("no complete paired transcripts are available")
        return
    # Preserve CER/alignment evidence even if the separate speaker evaluator
    # fails (for example, when the control ASR transcript is empty).
    transcript_by_id = {item["id"]: item for item in paired}
    text_comparisons = []
    for pair in eligible_pairs:
        transcript = transcript_by_id[pair["id"]]
        text_comparisons.append({"id": pair["id"], **compare_transcripts(
            pair["text"], transcript["control_text"], transcript["candidate_text"])})
    write_json(out_dir / "transcript_comparison.json", text_comparisons)
    quality_path = out_dir / "quality.json"
    command = [sys.executable, "-I", "-B", "-X", "utf8", str(ROOT / "benchmark" / "quality_eval.py"),
               "--pairs", str(eval_pairs_path), "--ref-wav", str(ref_wav),
               "--model-dir", baseline["speaker_model_dir"], "--transcripts", str(paired_path),
               "--out", str(quality_path)]
    report["quality_eval"] = run_child(command, out_dir, "quality_eval")
    if report["quality_eval"]["returncode"] != 0 or not quality_path.is_file():
        report["failures"].append(f"quality evaluator failed or did not produce {quality_path}")
        return
    result = validate_quality(eligible_pairs, paired, read_json(quality_path), {item["id"] for item in frozen})
    write_json(out_dir / "quality_comparison.json", result)
    report["quality_comparison"] = str((out_dir / "quality_comparison.json").resolve())
    report["failures"].extend(result["failures"])
    if not result["direct_candidate_vs_control_cer"]["complete"]:
        report["pending_review"].append(
            "Direct candidate-vs-control CER is incomplete because a control ASR transcript was empty or a pair was missing.")
    for sentence in frozen:
        if sha256(Path(sentence["control_wav"])) != sentence["control_wav_sha256"]:
            report["failures"].append(f"{sentence['id']}: frozen GPU control WAV changed during validation")
    for record in records:
        if record.get("candidate_wav") and sha256(Path(record["candidate_wav"])) != record["candidate_wav_sha256"]:
            report["failures"].append(f"{record['id']}: candidate WAV changed during validation")
    if sha256(ref_wav) != report["reference_wav_sha256"]:
        report["failures"].append("default reference WAV changed during validation")
    report["pending_review"].append(
        "Listen to GPU control and candidate WAVs for missed/repeated/truncated speech, unexpected silence or clipping, and audible seams; ASR and jump metrics are screening evidence.")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        validate_cli(args)
        out_dir = args.out_dir.expanduser().resolve()
        if out_dir.exists() and (not out_dir.is_dir() or any(out_dir.iterdir())):
            raise ValidationError(f"output directory must be new or empty: {out_dir}")
        out_dir.mkdir(parents=True, exist_ok=True)
    except (OSError, ValidationError) as exc:
        parser.error(str(exc))
    report: dict[str, Any] = {"schema_version": 1, "status": "running",
                              "failures": [], "pending_review": []}
    try:
        run(args, out_dir, report)
    except Exception as exc:
        report["error"] = exception_dict(exc)
        report["failures"].append(f"{type(exc).__name__}: {exc}")
    report["status"] = "failed" if report["failures"] else "review_required" if report["pending_review"] else "passed"
    write_json(out_dir / "acceptance.json", report)
    print(f"{report['status']}: {out_dir / 'acceptance.json'}", flush=True)
    return 1 if report["status"] == "failed" else 2 if report["status"] == "review_required" else 0


if __name__ == "__main__":
    raise SystemExit(main())
