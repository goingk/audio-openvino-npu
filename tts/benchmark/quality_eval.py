"""Evaluate paired TTS waveforms using the frozen NPU acceptance protocol.

The transcript values are supplied by an external ASR step. This script does
not import or run an ASR model. Speaker similarity is measured on CPU with the
Qwen3-TTS OpenVINO GenAI pipeline: the embedding returned while preparing a
voice clone is the output of the original CPU FP32 speaker encoder after its
normal mel preprocessing.
"""

from __future__ import annotations

import argparse
import json
import math
import string
import sys
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import openvino as ov
import openvino_genai as genai
import soundfile as sf
from scipy.signal import resample_poly


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_DIR = ROOT / "models" / "Qwen3-TTS-12Hz-0.6B-Base-ov"

TARGET_SAMPLE_RATE = 24000
RMS_MIN_EXCLUSIVE = 1e-3
CLIPPING_ABS_THRESHOLD = 0.999
MAX_VOICE_COSINE_DROP = 0.05
SPEAKER_PROBE_TEXT = "测试。"
SPEAKER_PROBE_LANGUAGE = "Chinese"
SPEAKER_PROBE_MAX_NEW_TOKENS = 16
SPEAKER_PROBE_RNG_SEED = 0
SPEAKER_ICL_REF_TEXT = "测试"


class QualityEvalError(RuntimeError):
    """An input or evaluation error that should be shown without a traceback."""


def read_json(path: Path) -> Any:
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError as exc:
        raise QualityEvalError(f"JSON input not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise QualityEvalError(
            f"Invalid JSON in {path} at line {exc.lineno}, column {exc.colno}: {exc.msg}"
        ) from exc
    except OSError as exc:
        raise QualityEvalError(f"Cannot read JSON input {path}: {exc}") from exc


def resolve_path(value: Any, *, base_dir: Path | None = None) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise QualityEvalError(f"Expected a non-empty path string, got {value!r}")
    path = Path(value).expanduser()
    if not path.is_absolute() and base_dir is not None:
        path = base_dir / path
    return path.resolve()


def require_string(record: dict[str, Any], key: str, *, context: str) -> str:
    value = record.get(key)
    if not isinstance(value, str):
        raise QualityEvalError(f"{context}.{key} must be a string")
    return value


def load_pairs(path: Path) -> list[dict[str, Any]]:
    payload = read_json(path)
    if not isinstance(payload, list):
        raise QualityEvalError("--pairs JSON must contain a list of pair objects")

    base_dir = path.parent
    result: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for index, item in enumerate(payload):
        context = f"pairs[{index}]"
        if not isinstance(item, dict):
            raise QualityEvalError(f"{context} must be an object")
        pair_id = require_string(item, "id", context=context)
        if not pair_id:
            raise QualityEvalError(f"{context}.id must not be empty")
        if pair_id in seen_ids:
            raise QualityEvalError(f"Duplicate pair id: {pair_id}")
        seen_ids.add(pair_id)
        result.append(
            {
                "id": pair_id,
                "text": require_string(item, "text", context=context),
                "language": require_string(item, "language", context=context),
                "control_wav": resolve_path(item.get("control_wav"), base_dir=base_dir),
                "candidate_wav": resolve_path(item.get("candidate_wav"), base_dir=base_dir),
            }
        )
    if not result:
        raise QualityEvalError("--pairs JSON must contain at least one pair")
    return result


def load_transcripts(path: Path) -> dict[str, dict[str, str]]:
    payload = read_json(path)
    if not isinstance(payload, list):
        raise QualityEvalError("--transcripts JSON must contain a list of transcript objects")

    transcripts: dict[str, dict[str, str]] = {}
    for index, item in enumerate(payload):
        context = f"transcripts[{index}]"
        if not isinstance(item, dict):
            raise QualityEvalError(f"{context} must be an object")
        pair_id = require_string(item, "id", context=context)
        if pair_id in transcripts:
            raise QualityEvalError(f"Duplicate transcript id: {pair_id}")
        transcripts[pair_id] = {
            "control_text": require_string(item, "control_text", context=context),
            "candidate_text": require_string(item, "candidate_text", context=context),
        }
    return transcripts


def check_transcript_coverage(
    pairs: Iterable[dict[str, Any]], transcripts: dict[str, dict[str, str]]
) -> None:
    pair_ids = {pair["id"] for pair in pairs}
    transcript_ids = set(transcripts)
    missing = sorted(pair_ids - transcript_ids)
    extra = sorted(transcript_ids - pair_ids)
    if missing:
        raise QualityEvalError(f"Missing ASR transcript entries for pair ids: {missing}")
    if extra:
        raise QualityEvalError(f"Transcript entries have no matching pair ids: {extra}")


def decode_wav(path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    if not path.is_file():
        raise QualityEvalError(f"WAV input not found: {path}")
    try:
        audio, sample_rate = sf.read(path, dtype="float32", always_2d=False)
    except Exception as exc:  # soundfile exposes several format/backend exceptions
        raise QualityEvalError(f"Cannot decode WAV {path}: {exc}") from exc

    if audio.ndim == 2:
        channels = int(audio.shape[1])
        if channels == 0:
            mono = np.empty(0, dtype=np.float32)
        else:
            mono = audio.mean(axis=1, dtype=np.float64).astype(np.float32)
    elif audio.ndim == 1:
        channels = 1
        mono = audio.astype(np.float32, copy=False)
    else:
        raise QualityEvalError(f"Unsupported WAV shape {audio.shape} for {path}")

    if sample_rate <= 0:
        raise QualityEvalError(f"Invalid sample rate {sample_rate} for {path}")

    sample_count = int(mono.size)
    non_empty = sample_count > 0
    finite = bool(np.isfinite(mono).all()) if non_empty else False
    if non_empty and finite:
        rms: float | None = float(
            np.sqrt(np.mean(np.square(mono, dtype=np.float64), dtype=np.float64))
        )
        clipping_ratio: float | None = float(np.mean(np.abs(mono) >= CLIPPING_ABS_THRESHOLD))
    else:
        rms = None
        clipping_ratio = None

    duration_seconds = sample_count / float(sample_rate)
    rms_pass = rms is not None and rms > RMS_MIN_EXCLUSIVE
    report = {
        "path": str(path),
        "sample_rate": int(sample_rate),
        "channels": channels,
        "sample_count": sample_count,
        "duration_seconds": duration_seconds,
        "non_empty": non_empty,
        "finite": finite,
        "rms": rms,
        "rms_above_threshold": rms_pass,
        "clipping_ratio": clipping_ratio,
        "sanity_all_pass": bool(non_empty and finite and rms_pass),
    }
    return mono, report


def to_24khz_tensor(audio: np.ndarray, sample_rate: int) -> ov.Tensor:
    if audio.ndim != 1:
        raise QualityEvalError(f"Speaker-encoder input must be mono, got shape {audio.shape}")
    if audio.size == 0:
        raise QualityEvalError("Speaker-encoder input is empty")
    if not np.isfinite(audio).all():
        raise QualityEvalError("Speaker-encoder input contains non-finite samples")

    resampled = audio.astype(np.float32, copy=False)
    if sample_rate != TARGET_SAMPLE_RATE:
        common = math.gcd(int(sample_rate), TARGET_SAMPLE_RATE)
        up = TARGET_SAMPLE_RATE // common
        down = int(sample_rate) // common
        resampled = resample_poly(resampled, up, down).astype(np.float32, copy=False)
    resampled = np.ascontiguousarray(resampled.reshape(-1), dtype=np.float32)
    return ov.Tensor(resampled)


def tensor_values(tensor: Any) -> np.ndarray:
    if tensor is None:
        raise QualityEvalError("OpenVINO GenAI returned no speaker_embedding")
    data = getattr(tensor, "data", None)
    if data is None:
        raise QualityEvalError("speaker_embedding does not expose tensor data")
    values = np.asarray(data, dtype=np.float32).reshape(-1)
    if values.size == 0:
        raise QualityEvalError("OpenVINO GenAI returned an empty speaker_embedding")
    if not np.isfinite(values).all():
        raise QualityEvalError("speaker_embedding contains non-finite values")
    return values


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float | None:
    if left.shape != right.shape:
        raise QualityEvalError(
            f"Speaker embedding shapes differ: {left.shape} vs {right.shape}"
        )
    left_norm = float(np.linalg.norm(left.astype(np.float64)))
    right_norm = float(np.linalg.norm(right.astype(np.float64)))
    if left_norm == 0.0 or right_norm == 0.0:
        return None
    numerator = float(np.dot(left.astype(np.float64), right.astype(np.float64)))
    return numerator / (left_norm * right_norm)


class SpeakerEmbeddingExtractor:
    """Load the CPU TTS pipeline once and expose probe-based embeddings."""

    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        self.mode = "audio_only"
        self.fallback_triggered = False
        self.fallback_error: dict[str, str] | None = None
        self.probe_modes: dict[str, str] = {}
        self.load_seconds: float | None = None
        self.pipeline: Any | None = None

    def load(self) -> None:
        if not self.model_dir.is_dir():
            raise QualityEvalError(f"TTS IR model directory not found: {self.model_dir}")
        started = time.perf_counter()
        self.pipeline = genai.Text2SpeechPipeline(str(self.model_dir), "CPU")
        self.load_seconds = time.perf_counter() - started

    def extract(
        self, role: str, audio: np.ndarray, sample_rate: int
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if self.pipeline is None:
            raise RuntimeError("SpeakerEmbeddingExtractor.load() must be called first")

        ref_audio = to_24khz_tensor(audio, sample_rate)
        use_fallback = self.mode == "icl_reference_text"
        if not use_fallback:
            try:
                embedding = self._probe(ref_audio, use_fallback=False)
                self.probe_modes[role] = "audio_only"
            except Exception as exc:  # the GenAI assertion is backend/version specific
                self.fallback_triggered = True
                self.fallback_error = {"type": type(exc).__name__, "message": str(exc)}
                self.mode = "icl_reference_text"
                embedding = self._probe(ref_audio, use_fallback=True)
                self.probe_modes[role] = "icl_reference_text"
        else:
            embedding = self._probe(ref_audio, use_fallback=True)
            self.probe_modes[role] = "icl_reference_text"

        details = {
            "mode": self.probe_modes[role],
            "embedding_dimension": int(embedding.size),
            "embedding_dtype": "float32",
        }
        return embedding, details

    def _probe(self, ref_audio: ov.Tensor, *, use_fallback: bool) -> np.ndarray:
        config_kwargs: dict[str, Any] = {
            "language": SPEAKER_PROBE_LANGUAGE,
            "ref_audio": ref_audio,
            "max_new_tokens": SPEAKER_PROBE_MAX_NEW_TOKENS,
            "rng_seed": SPEAKER_PROBE_RNG_SEED,
        }
        if use_fallback:
            config_kwargs["ref_text"] = SPEAKER_ICL_REF_TEXT
        config = genai.SpeechGenerationConfig(**config_kwargs)
        result = self.pipeline.generate(SPEAKER_PROBE_TEXT, generation_config=config)
        return tensor_values(result.speaker_embedding)

    def report(self) -> dict[str, Any]:
        mode_description = {
            "audio_only": "ref_audio only",
            "icl_reference_text": "ref_audio with ref_text='测试' (ICL fallback)",
        }[self.mode]
        return {
            "pipeline": "openvino_genai.Text2SpeechPipeline",
            "device": "CPU",
            "model_dir": str(self.model_dir),
            "pipeline_load_count": 1,
            "pipeline_load_seconds": self.load_seconds,
            "probe_text": SPEAKER_PROBE_TEXT,
            "probe_language": SPEAKER_PROBE_LANGUAGE,
            "probe_max_new_tokens": SPEAKER_PROBE_MAX_NEW_TOKENS,
            "probe_rng_seed": SPEAKER_PROBE_RNG_SEED,
            "icl_fallback_ref_text": SPEAKER_ICL_REF_TEXT,
            "fallback_triggered": self.fallback_triggered,
            "fallback_error": self.fallback_error,
            "final_mode": self.mode,
            "final_mode_description": mode_description,
            "probe_mode_by_audio": self.probe_modes,
            "note": (
                "Embeddings are taken from the generate result used to prepare the "
                "CPU FP32 voice-clone speaker path; no separate frontend was used."
            ),
        }


def normalize_transcript(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    kept: list[str] = []
    for char in normalized:
        if char.isspace():
            continue
        if char in string.punctuation:
            continue
        if unicodedata.category(char).startswith("P"):
            continue
        kept.append(char)
    return "".join(kept)


def edit_distance(reference: str, hypothesis: str) -> int:
    """Levenshtein distance with insertion, deletion, and substitution cost 1."""
    if len(reference) < len(hypothesis):
        reference, hypothesis = hypothesis, reference
    previous = list(range(len(hypothesis) + 1))
    for ref_index, ref_char in enumerate(reference, start=1):
        current = [ref_index]
        for hyp_index, hyp_char in enumerate(hypothesis, start=1):
            insertion = current[hyp_index - 1] + 1
            deletion = previous[hyp_index] + 1
            substitution = previous[hyp_index - 1] + (ref_char != hyp_char)
            current.append(min(insertion, deletion, substitution))
        previous = current
    return previous[-1]


def cer_detail(reference: str, hypothesis: str) -> dict[str, Any]:
    if not reference:
        raise QualityEvalError("CER reference is empty after transcript normalization")
    distance = edit_distance(reference, hypothesis)
    return {
        "edit_distance": distance,
        "reference_characters": len(reference),
        "cer": distance / len(reference),
    }


def duration_comparison(control: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    control_seconds = float(control["duration_seconds"])
    candidate_seconds = float(candidate["duration_seconds"])
    ratio = candidate_seconds / control_seconds if control_seconds > 0.0 else None
    return {
        "control_seconds": control_seconds,
        "candidate_seconds": candidate_seconds,
        "candidate_over_control": ratio,
        "candidate_shorter_than_control": (
            candidate_seconds < control_seconds if ratio is not None else None
        ),
        "candidate_longer_than_control": (
            candidate_seconds > control_seconds if ratio is not None else None
        ),
    }


def finite_values(values: Iterable[float | None]) -> list[float]:
    return [float(value) for value in values if value is not None and math.isfinite(value)]


def evaluate(
    pairs: list[dict[str, Any]],
    transcripts: dict[str, dict[str, str]],
    ref_wav_path: Path,
    model_dir: Path,
) -> dict[str, Any]:
    check_transcript_coverage(pairs, transcripts)

    reference_audio, reference_waveform = decode_wav(ref_wav_path)
    if not reference_waveform["sanity_all_pass"]:
        raise QualityEvalError(
            "Reference WAV failed waveform sanity checks: "
            f"finite={reference_waveform['finite']}, non_empty={reference_waveform['non_empty']}, "
            f"rms={reference_waveform['rms']}"
        )

    extractor = SpeakerEmbeddingExtractor(model_dir)
    extractor.load()
    reference_embedding, reference_embedding_details = extractor.extract(
        "reference", reference_audio, reference_waveform["sample_rate"]
    )

    pair_reports: list[dict[str, Any]] = []
    control_total_edit = 0
    control_ref_chars = 0
    candidate_total_edit = 0
    candidate_ref_chars = 0

    for pair in pairs:
        pair_id = pair["id"]
        transcript = transcripts[pair_id]
        control_audio, control_waveform = decode_wav(pair["control_wav"])
        candidate_audio, candidate_waveform = decode_wav(pair["candidate_wav"])

        expected_normalized = normalize_transcript(pair["text"])
        control_normalized = normalize_transcript(transcript["control_text"])
        candidate_normalized = normalize_transcript(transcript["candidate_text"])
        control_cer = cer_detail(expected_normalized, control_normalized)
        candidate_cer = cer_detail(control_normalized, candidate_normalized)
        control_total_edit += control_cer["edit_distance"]
        control_ref_chars += control_cer["reference_characters"]
        candidate_total_edit += candidate_cer["edit_distance"]
        candidate_ref_chars += candidate_cer["reference_characters"]

        control_embedding = None
        candidate_embedding = None
        control_extract_error = None
        candidate_extract_error = None
        if control_waveform["sanity_all_pass"]:
            control_embedding, _ = extractor.extract(
                f"{pair_id}:control", control_audio, control_waveform["sample_rate"]
            )
        else:
            control_extract_error = "control WAV failed waveform sanity checks"

        if candidate_waveform["sanity_all_pass"]:
            candidate_embedding, _ = extractor.extract(
                f"{pair_id}:candidate", candidate_audio, candidate_waveform["sample_rate"]
            )
        else:
            candidate_extract_error = "candidate WAV failed waveform sanity checks"

        control_cos_ref = (
            cosine_similarity(control_embedding, reference_embedding)
            if control_embedding is not None
            else None
        )
        candidate_cos_ref = (
            cosine_similarity(candidate_embedding, reference_embedding)
            if candidate_embedding is not None
            else None
        )
        cos_control = (
            cosine_similarity(control_embedding, reference_embedding)
            if control_embedding is not None
            else None
        )
        cos_candidate = (
            cosine_similarity(candidate_embedding, reference_embedding)
            if candidate_embedding is not None
            else None
        )
        drop = (
            float(cos_control - cos_candidate)
            if cos_control is not None and cos_candidate is not None
            else None
        )
        voice_pass = drop is not None and drop <= MAX_VOICE_COSINE_DROP

        pair_reports.append(
            {
                "id": pair_id,
                "text": pair["text"],
                "language": pair["language"],
                "transcripts": {
                    "control_text": transcript["control_text"],
                    "candidate_text": transcript["candidate_text"],
                    "expected_normalized": expected_normalized,
                    "control_normalized": control_normalized,
                    "candidate_normalized": candidate_normalized,
                    "expected_normalized_characters": len(expected_normalized),
                    "control_normalized_characters": len(control_normalized),
                    "candidate_normalized_characters": len(candidate_normalized),
                },
                "cer_control_vs_text": control_cer,
                "cer_candidate_vs_control": candidate_cer,
                "waveforms": {
                    "control": control_waveform,
                    "candidate": candidate_waveform,
                    "duration_comparison": duration_comparison(
                        control_waveform, candidate_waveform
                    ),
                },
                "speaker": {
                    "reference_embedding_dimension": int(reference_embedding.size),
                    "control_embedding_dimension": (
                        int(control_embedding.size) if control_embedding is not None else None
                    ),
                    "candidate_embedding_dimension": (
                        int(candidate_embedding.size) if candidate_embedding is not None else None
                    ),
                    "control_cos_reference": control_cos_ref,
                    "candidate_cos_reference": candidate_cos_ref,
                    "cos_control": cos_control,
                    "cos_candidate": cos_candidate,
                    "drop": drop,
                    "control_extraction_error": control_extract_error,
                    "candidate_extraction_error": candidate_extract_error,
                },
                "voice_gate": {
                    "formula": "drop = cos_control - cos_candidate",
                    "threshold": MAX_VOICE_COSINE_DROP,
                    "operator": "<=",
                    "pass": voice_pass,
                },
            }
        )

    control_overall_cer = control_total_edit / control_ref_chars
    candidate_overall_cer = candidate_total_edit / candidate_ref_chars
    cos_controls = finite_values(item["speaker"]["cos_control"] for item in pair_reports)
    cos_candidates = finite_values(item["speaker"]["cos_candidate"] for item in pair_reports)
    drops = finite_values(item["speaker"]["drop"] for item in pair_reports)
    passed_ids = [item["id"] for item in pair_reports if item["voice_gate"]["pass"]]
    failed_ids = [item["id"] for item in pair_reports if not item["voice_gate"]["pass"]]
    voice_all_pass = bool(len(passed_ids) == len(pair_reports) and pair_reports)

    return {
        "protocol": {
            "transcript_normalization": (
                "Unicode NFKC, casefold, remove all whitespace, all Unicode P-category "
                "punctuation, and ASCII punctuation; digits are unchanged"
            ),
            "cer": "Levenshtein edit distance / reference character count",
            "per_pair_cer_references": {
                "cer_control_vs_text": "input pair text is the reference",
                "cer_candidate_vs_control": "control ASR transcript is the reference",
            },
            "overall_cer": (
                "sum edit distances / sum reference characters across all pairs, by the "
                "two definitions above"
            ),
            "speaker_similarity": (
                "dot product / product of L2 norms for OpenVINO GenAI Qwen3-TTS CPU "
                "speaker_embedding; both WAV embeddings and the reference embedding use "
                "the same initial voice-clone probe path"
            ),
            "duration_ratio": "candidate duration seconds / control duration seconds",
        },
        "thresholds": {
            "max_voice_cosine_drop": MAX_VOICE_COSINE_DROP,
            "voice_gate_operator": "drop <= max_voice_cosine_drop",
            "cer_operator": "candidate_overall_cer <= control_overall_cer",
            "cer_contributes_to_all_pass": False,
            "rms_min_exclusive": RMS_MIN_EXCLUSIVE,
            "clipping_abs_amplitude_inclusive": CLIPPING_ABS_THRESHOLD,
            "target_speaker_sample_rate": TARGET_SAMPLE_RATE,
            "speaker_probe_max_new_tokens": SPEAKER_PROBE_MAX_NEW_TOKENS,
            "speaker_probe_rng_seed": SPEAKER_PROBE_RNG_SEED,
        },
        "speaker_embedding_usage": extractor.report(),
        "reference_audio": {
            "waveform": reference_waveform,
            "embedding": reference_embedding_details,
        },
        "pairs": pair_reports,
        "summary": {
            "pair_count": len(pair_reports),
            "cer": {
                "control_vs_text": {
                    "total_edit_distance": control_total_edit,
                    "total_reference_characters": control_ref_chars,
                    "overall_cer": control_overall_cer,
                },
                "candidate_vs_control": {
                    "total_edit_distance": candidate_total_edit,
                    "total_reference_characters": candidate_ref_chars,
                    "overall_cer": candidate_overall_cer,
                },
                "comparison": {
                    "control_overall_cer": control_overall_cer,
                    "candidate_overall_cer": candidate_overall_cer,
                    "operator": "<=",
                    "candidate_le_control": candidate_overall_cer <= control_overall_cer,
                    "used_for_all_pass": False,
                },
            },
            "voice": {
                "mean_control_cosine": float(np.mean(cos_controls)) if cos_controls else None,
                "mean_candidate_cosine": float(np.mean(cos_candidates)) if cos_candidates else None,
                "mean_drop": float(np.mean(drops)) if drops else None,
                "max_drop": float(np.max(drops)) if drops else None,
                "min_drop": float(np.min(drops)) if drops else None,
                "threshold": MAX_VOICE_COSINE_DROP,
                "pass_pair_ids": passed_ids,
                "fail_pair_ids": failed_ids,
                "all_pass": voice_all_pass,
            },
            "all_pass": voice_all_pass,
            "all_pass_scope": "voice cosine drop gate only",
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate paired TTS WAVs against the frozen NPU quality protocol"
    )
    parser.add_argument("--pairs", required=True, type=Path, help="paired WAV JSON list")
    parser.add_argument("--ref-wav", required=True, type=Path, help="default reference WAV")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=DEFAULT_MODEL_DIR,
        help=f"Qwen3-TTS TTS IR directory (default: {DEFAULT_MODEL_DIR})",
    )
    parser.add_argument(
        "--transcripts",
        type=Path,
        help="external ASR transcript JSON (required for CER evaluation)",
    )
    parser.add_argument("--out", required=True, type=Path, help="output JSON report")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.transcripts is None:
        parser.error(
            "--transcripts is required: CER needs JSON produced by the external ASR step"
        )

    try:
        pairs_path = args.pairs.expanduser().resolve()
        transcripts_path = args.transcripts.expanduser().resolve()
        ref_wav_path = args.ref_wav.expanduser().resolve()
        model_dir = args.model_dir.expanduser().resolve()
        out_path = args.out.expanduser().resolve()

        pairs = load_pairs(pairs_path)
        transcripts = load_transcripts(transcripts_path)
        check_transcript_coverage(pairs, transcripts)

        print(f"Loading CPU TTS speaker path from {model_dir} ...", file=sys.stderr, flush=True)
        report = evaluate(pairs, transcripts, ref_wav_path, model_dir)
        report = {
            "schema_version": 1,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "inputs": {
                "pairs": str(pairs_path),
                "transcripts": str(transcripts_path),
                "ref_wav": str(ref_wav_path),
                "model_dir": str(model_dir),
            },
            **report,
        }

        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        print(f"Quality report written to {out_path}", file=sys.stderr, flush=True)
        return 0
    except QualityEvalError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
