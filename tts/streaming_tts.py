"""Low-latency Qwen3-TTS streaming over native codec-frame generation.

The native pipeline entry point is expected to be::

    pipe.generate_codec_stream(text, speaker_embedding, generation_config,
                               callback, chunk_frames)

``callback`` receives an owning ``[N, 16]`` int64 tensor and returns ``False``
to cancel.  There is deliberately no fallback to ``Text2SpeechPipeline.generate``
for streaming sessions: falling back would hide a non-streaming implementation.

The codec decoder is run in a dedicated thread against an independent
OpenVINO ``InferRequest``.  Generated codes are moved through a bounded,
frame-counted queue, and audio is decoded in chronological chunks.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import sys
import threading
import time
from copy import deepcopy
from collections import OrderedDict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Deque, Mapping, Sequence

import numpy as np


ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models" / "Qwen3-TTS-12Hz-0.6B-Base-ov"
REFERENCE_META = ROOT / "assets" / "reference.json"
DEFAULT_REFERENCE_AUDIO = ROOT / "Voice Repository" / "八重神子.wav"
DEFAULT_REFERENCE_TEXT = "哎呀，小家伙，你对我的口味了解得很清楚吗？"
TARGET_SAMPLE_RATE = 24_000
CODEC_FRAME_SAMPLES = 1_920
CODEC_GROUPS = 16


class StreamingTTSError(RuntimeError):
    """Base error for streaming generation."""


class StreamingSessionBusy(StreamingTTSError):
    """Raised when one StreamingTTS object is asked to run two sessions."""


class NativeStreamingUnavailable(StreamingTTSError):
    """Raised when the loaded GenAI build has no codec-frame stream API."""


class GenAIBackendError(StreamingTTSError):
    """Raised when the requested GenAI package cannot be selected safely."""


class StreamingRunError(StreamingTTSError):
    """A failed run, including the amount of audio already delivered."""

    def __init__(
        self,
        message: str,
        *,
        emitted_samples: int,
        acknowledged_samples: int = 0,
        generated_frames: int,
        stage: str,
    ) -> None:
        super().__init__(message)
        self.emitted_samples = emitted_samples
        self.acknowledged_samples = acknowledged_samples
        self.generated_frames = generated_frames
        self.stage = stage


class PCMCallbackError(StreamingRunError):
    """The on_pcm callback raised an exception."""


class NonFiniteAudioError(StreamingRunError):
    """The decoder produced NaN or infinity; that block was rejected."""


class CodecDecodeError(StreamingRunError):
    """The independent decoder failed or returned an invalid waveform."""


class NativeGenerationError(StreamingRunError):
    """The native codec-generation call failed."""


@dataclass(frozen=True)
class StreamingTTSResult:
    """Outcome and basic timings for one generated stream.

    ``status`` is one of ``ok``, ``cancelled``, ``incomplete``, or ``error``.
    Only a native ``eos`` stop reason is ``ok``.  Runtime
    generate/decode/callback failures are returned with ``status='error'``
    instead of being raised after audio delivery has begun.
    """

    stop_reason: str
    generated_frames: int
    emitted_samples: int
    decoded_chunks: int
    cancelled: bool
    native_seconds: float
    decode_seconds: float
    total_seconds: float
    first_code_seconds: float | None
    first_pcm_seconds: float | None
    voice_cache_hit: bool
    voice_prepare_seconds: float
    status: str = "ok"
    error: str | None = None
    error_stage: str | None = None
    error_type: str | None = None
    acknowledged_samples: int = 0


@dataclass(frozen=True)
class VoicePreparationReport:
    """Timing and provenance for the cached clone artifacts."""

    cache_hit: bool
    source: str
    resolve_seconds: float
    initial_prepare_seconds: float
    speaker_embedding: Any
    ref_codec_ids: Any


@dataclass(frozen=True)
class _VoiceArtifacts:
    speaker_embedding: Any
    ref_codec_ids: Any
    source: str
    initial_prepare_seconds: float


_VOICE_CACHE: "OrderedDict[str, _VoiceArtifacts]" = OrderedDict()
_VOICE_CACHE_LOCK = threading.Lock()
_VOICE_CACHE_CAPACITY = 8
_VOICE_CACHE_GENERATION = 0


def clear_voice_cache() -> None:
    """Clear the process-local clone artifact cache."""

    global _VOICE_CACHE_GENERATION
    with _VOICE_CACHE_LOCK:
        _VOICE_CACHE.clear()
        _VOICE_CACHE_GENERATION += 1


def _json_fingerprint(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _windows_file_change_signature(path: Path) -> tuple[int, str] | None:
    """Return NTFS ChangeTime and file id without reading the file body."""

    if os.name != "nt":
        return None
    try:
        import ctypes
        import msvcrt
        from ctypes import wintypes

        class FileBasicInfo(ctypes.Structure):
            _fields_ = (
                ("creation_time", ctypes.c_longlong),
                ("last_access_time", ctypes.c_longlong),
                ("last_write_time", ctypes.c_longlong),
                ("change_time", ctypes.c_longlong),
                ("file_attributes", wintypes.DWORD),
            )

        class FileIdInfo(ctypes.Structure):
            _fields_ = (
                ("volume_serial_number", ctypes.c_ulonglong),
                ("file_id", ctypes.c_ubyte * 16),
            )

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        query = kernel32.GetFileInformationByHandleEx
        query.argtypes = (
            wintypes.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.DWORD,
        )
        query.restype = wintypes.BOOL
        with path.open("rb") as stream:
            handle = msvcrt.get_osfhandle(stream.fileno())
            basic = FileBasicInfo()
            if not query(handle, 0, ctypes.byref(basic), ctypes.sizeof(basic)):
                return None
            file_id = FileIdInfo()
            if not query(handle, 18, ctypes.byref(file_id), ctypes.sizeof(file_id)):
                return None
        identity = f"{file_id.volume_serial_number:016x}:{bytes(file_id.file_id).hex()}"
        return int(basic.change_time), identity
    except (OSError, ValueError):
        return None


def _file_change_signature(path: Path) -> tuple[int | None, ...]:
    """Metadata-only signature that changes when content is replaced."""

    stat = path.stat()
    native = _windows_file_change_signature(path)
    change_time, file_id = native if native is not None else (None, None)
    return (
        stat.st_dev,
        stat.st_ino,
        stat.st_size,
        stat.st_mtime_ns,
        stat.st_ctime_ns,
        change_time,
        file_id,
    )


def _coerce_ov_tensor(value: Any) -> Any:
    """Own supplied artifacts so later caller mutations cannot change a cache hit."""
    import openvino as ov

    data = value if isinstance(value, np.ndarray) else getattr(value, "data", value)
    return ov.Tensor(np.array(data, copy=True, order="C"))


def _own_array(value: Any, dtype: Any) -> np.ndarray:
    """Copy OpenVINO tensors and ndarrays without assuming ``.data``'s type."""

    if isinstance(value, np.ndarray):
        return np.array(value, dtype=dtype, copy=True, order="C")
    data = getattr(value, "data", value)
    if isinstance(data, memoryview):
        return np.array(data, dtype=dtype, copy=True, order="C")
    if isinstance(data, np.ndarray):
        return np.array(data, dtype=dtype, copy=True, order="C")
    return np.asarray(data, dtype=dtype).copy(order="C")


def _codes_array(value: Any) -> np.ndarray:
    """Return an owning ``[T, 16]`` int64 view of native codec artifacts."""

    try:
        raw = _own_array(value, np.int64)
    except Exception as exc:
        raise ValueError(f"codec tensor has no readable data: {exc}") from exc
    if raw.ndim == 3 and raw.shape[0] == 1:
        raw = raw[0]
    if raw.ndim != 2 or raw.shape[1] != CODEC_GROUPS:
        raise ValueError(
            f"codec tensor must be [T,{CODEC_GROUPS}] or [1,T,{CODEC_GROUPS}]; got {raw.shape}"
        )
    return np.ascontiguousarray(raw, dtype=np.int64)


def _as_codes(value: Any) -> np.ndarray:
    """Take an owning snapshot; native callback memory may be transient."""

    try:
        raw = _own_array(value, np.int64)
    except Exception as exc:  # pragma: no cover - native binding shape errors
        raise ValueError(f"codec callback tensor has no readable data: {exc}") from exc
    if raw.ndim != 2 or raw.shape[1] != CODEC_GROUPS:
        raise ValueError(
            f"codec callback must be [N,{CODEC_GROUPS}] int64; got {raw.shape}"
        )
    if raw.shape[0] == 0:
        return np.empty((0, CODEC_GROUPS), dtype=np.int64)
    return raw


class _FrameQueue:
    """A bounded queue whose capacity is measured in codec frames."""

    def __init__(self, max_frames: int) -> None:
        self._capacity = int(max_frames)
        self._items: Deque[np.ndarray] = deque()
        self._queued_frames = 0
        self._closed = False
        self._aborted = False
        self._condition = threading.Condition()

    def push(self, codes: np.ndarray) -> bool:
        n_frames = len(codes)
        if n_frames == 0:
            return True
        if n_frames > self._capacity:
            raise ValueError(
                f"one callback batch ({n_frames} frames) exceeds queue_maxsize={self._capacity}; "
                "native_chunk_frames must not exceed queue_maxsize"
            )
        with self._condition:
            while (
                not self._closed
                and not self._aborted
                and self._queued_frames + n_frames > self._capacity
            ):
                self._condition.wait(timeout=0.05)
            if self._closed or self._aborted:
                return False
            self._items.append(codes)
            self._queued_frames += n_frames
            self._condition.notify_all()
            return True

    def get(self) -> np.ndarray | None:
        with self._condition:
            while not self._items and not self._closed and not self._aborted:
                self._condition.wait(timeout=0.05)
            if self._aborted:
                return None
            if self._items:
                item = self._items.popleft()
                self._queued_frames -= len(item)
                self._condition.notify_all()
                return item
            return None

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()

    def abort(self) -> None:
        with self._condition:
            self._aborted = True
            self._items.clear()
            self._queued_frames = 0
            self._condition.notify_all()


class _OVCodecDecoder:
    """Independent OpenVINO decoder requests, one worker uses them serially."""

    def __init__(
        self,
        model_path: Path,
        device: str,
        *,
        left_context_frames: int,
        chunk_frames: int,
        reference_frames: int,
        right_context_frames: int,
        static_length: int | None,
        properties: Mapping[str, Any] | None,
    ) -> None:
        import openvino as ov

        self._ov = ov
        self._model_path = Path(model_path)
        self._core = ov.Core()
        props = dict(properties or {})
        self._requests: dict[int, Any] = {}
        self._static_length = static_length
        dynamic = static_length is None and not any(
            token in device.upper() for token in ("GPU", "NPU")
        )
        if dynamic:
            model = self._core.read_model(self._model_path)
            compiled = self._core.compile_model(model, device, props)
            self._requests[0] = compiled.create_infer_request()
        else:
            first_window = reference_frames + chunk_frames + right_context_frames
            steady_window = max(left_context_frames, reference_frames) + chunk_frames + right_context_frames
            lengths = {int(static_length)} if static_length is not None else {
                first_window,
                steady_window,
            }
            if static_length is not None and static_length < max(first_window, steady_window):
                raise ValueError(
                    "decoder_static_length must include the complete reference prefix "
                    f"({reference_frames} frames) plus a {chunk_frames}-frame block and "
                    f"{right_context_frames} right-context frames; need at least "
                    f"{max(first_window, steady_window)}"
                )
            for length in sorted(lengths):
                model = self._core.read_model(self._model_path)
                model.reshape({"audio_codes": [1, CODEC_GROUPS, length]})
                compiled = self._core.compile_model(model, device, props)
                self._requests[length] = compiled.create_infer_request()

    def _request_for(self, frames: int) -> tuple[Any, int]:
        if 0 in self._requests:
            return self._requests[0], frames
        eligible = [length for length in self._requests if length >= frames]
        if not eligible:
            raise ValueError(
                f"decoder needs a window of {frames} frames, but configured static lengths are "
                f"{sorted(self._requests)}"
            )
        length = min(eligible)
        return self._requests[length], length

    def decode(
        self, prefix: np.ndarray, target: np.ndarray, right_context: np.ndarray
    ) -> np.ndarray:
        real = np.concatenate((prefix, target, right_context), axis=0)
        request, window = self._request_for(len(real))
        if window == 0:
            packed = np.ascontiguousarray(real.T[None, :, :], dtype=np.int64)
        else:
            packed = np.zeros((1, CODEC_GROUPS, window), dtype=np.int64)
            packed[0, :, : len(real)] = real.T
        output = request.infer({"audio_codes": self._ov.Tensor(packed)})
        waveform_any = output.get("waveform") if hasattr(output, "get") else output["waveform"]
        waveform = _own_array(waveform_any, np.float32).reshape(-1)
        required = (len(prefix) + len(target)) * CODEC_FRAME_SAMPLES
        if waveform.size < required:
            raise ValueError(
                f"decoder returned {waveform.size} samples, expected at least {required}"
            )
        begin = len(prefix) * CODEC_FRAME_SAMPLES
        end = begin + len(target) * CODEC_FRAME_SAMPLES
        return np.ascontiguousarray(waveform[begin:end], dtype=np.float32)


@dataclass(frozen=True)
class _PumpFailure:
    stage: str
    error: BaseException
    failed_chunk_samples: int


class _DecoderPump:
    def __init__(
        self,
        *,
        frame_queue: _FrameQueue,
        decoder: Any,
        on_pcm: Callable[[np.ndarray], Any],
        cancel_event: threading.Event,
        chunk_frames: int,
        left_context_frames: int,
        right_context_frames: int,
        reference_codes: np.ndarray,
        started_at: float,
    ) -> None:
        self._queue = frame_queue
        self._decoder = decoder
        self._on_pcm = on_pcm
        self._cancel = cancel_event
        self._chunk = chunk_frames
        self._left = left_context_frames
        self._right = right_context_frames
        self._started_at = started_at
        self._pending: Deque[np.ndarray] = deque()
        # The first decode must retain every reference codec frame.  Only
        # after that decode do we trim history to left_context_frames.
        self._history: Deque[np.ndarray] = deque(reference_codes)
        self._chunk_index = 0
        self.emitted_samples = 0
        self.acknowledged_samples = 0
        self.decoded_chunks = 0
        self.decode_seconds = 0.0
        self.first_pcm_seconds: float | None = None
        self.failure: _PumpFailure | None = None
        self.thread = threading.Thread(target=self._run, name="tts-codec-decoder", daemon=True)

    def start(self) -> None:
        self.thread.start()

    def join(self) -> None:
        self.thread.join()

    def _take(self, count: int) -> list[np.ndarray]:
        rows: list[np.ndarray] = []
        while len(rows) < count:
            rows.append(self._pending.popleft())
        return rows

    def _prefix(self) -> np.ndarray:
        if not self._history:
            return np.empty((0, CODEC_GROUPS), dtype=np.int64)
        return np.ascontiguousarray(np.stack(tuple(self._history), axis=0), dtype=np.int64)

    def _decode_one(self, count: int) -> bool:
        target_rows = self._take(count)
        target = np.ascontiguousarray(np.stack(target_rows, axis=0), dtype=np.int64)
        right_count = min(self._right, len(self._pending))
        right_rows = self._take(right_count) if right_count else []
        right = (
            np.ascontiguousarray(np.stack(right_rows, axis=0), dtype=np.int64)
            if right_rows
            else np.empty((0, CODEC_GROUPS), dtype=np.int64)
        )
        prefix = self._prefix()

        decode_started = time.perf_counter()
        try:
            pcm = self._decoder.decode(prefix, target, right)
        except BaseException as exc:
            self.failure = _PumpFailure("decode", exc, count * CODEC_FRAME_SAMPLES)
            self._cancel.set()
            return False
        self.decode_seconds += time.perf_counter() - decode_started

        try:
            pcm = np.ascontiguousarray(pcm, dtype=np.float32).reshape(-1)
            expected = count * CODEC_FRAME_SAMPLES
            if len(pcm) != expected:
                raise ValueError(f"decoded {len(pcm)} samples; expected {expected}")
            if not np.isfinite(pcm).all():
                raise ValueError("decoded waveform contains NaN or infinity")
        except BaseException as exc:
            self.failure = _PumpFailure("nonfinite", exc, count * CODEC_FRAME_SAMPLES)
            self._cancel.set()
            return False

        # Delivery happens before the callback runs.  A callback exception
        # therefore leaves this block counted in emitted_samples while
        # acknowledged_samples still describes only completed callbacks.
        self.emitted_samples += len(pcm)
        delivered_at = time.perf_counter()
        try:
            keep_going = self._on_pcm(pcm)
        except BaseException as exc:
            self.failure = _PumpFailure("callback", exc, len(pcm))
            self._cancel.set()
            return False

        self.acknowledged_samples += len(pcm)
        self.decoded_chunks += 1
        if self.first_pcm_seconds is None:
            self.first_pcm_seconds = delivered_at - self._started_at
        self._chunk_index += 1

        self._history.extend(target_rows)
        if len(self._history) > self._left:
            while len(self._history) > self._left:
                self._history.popleft()

        # right_rows were popped in forward order.  Put each exactly once back
        # at the front, preserving order and without duplicating look-ahead.
        self._pending.extendleft(reversed(right_rows))

        if keep_going is False or self._cancel.is_set():
            self._cancel.set()
            return False
        return True

    def _run(self) -> None:
        try:
            while not self._cancel.is_set():
                batch = self._queue.get()
                if batch is None:
                    break
                self._pending.extend(batch)
                while not self._cancel.is_set():
                    target = self._chunk
                    if len(self._pending) < target + self._right:
                        break
                    if not self._decode_one(target):
                        self._queue.abort()
                        return

            if self._cancel.is_set():
                return
            while self._pending:
                if not self._decode_one(min(self._chunk, len(self._pending))):
                    self._queue.abort()
                    return
        except BaseException as exc:  # keep worker failures visible to caller
            self.failure = _PumpFailure("worker", exc, 0)
            self._cancel.set()
            self._queue.abort()


class StreamingTTS:
    """Qwen3-TTS native codec streaming with an independent decoder thread.

    ``queue_maxsize`` counts queued codec frames, not audio samples.  The
    callback's ``N`` must therefore not exceed it.  ``chunk_frames`` is the
    number of new codec frames decoded per delivered PCM block; it is always
    4 or 8.  ``native_chunk_frames`` is the codec callback granularity of the
    native generator and may be 2, 4 or 8.  ``left_context_frames`` is only
    the retained history window after
    the first block.  ``decoder_static_length`` is an explicit benchmark/
    runtime candidate; ``None`` uses dynamic shapes on CPU and compiles the
    reference-aware first and steady-state windows on GPU/NPU.
    """

    def __init__(
        self,
        model_dir: str | os.PathLike[str] = MODEL_DIR,
        device: str = "CPU",
        *,
        decoder_device: str = "CPU",
        reference_audio: str | os.PathLike[str] | None = None,
        reference_text: str | None = None,
        language: str = "Chinese",
        seed: int | None = None,
        max_new_tokens: int | None = None,
        native_chunk_frames: int = 4,
        chunk_frames: int = 4,
        left_context_frames: int = 96,
        right_context_frames: int = 2,
        queue_maxsize: int = 32,
        decoder_static_length: int | None = None,
        decoder_properties: Mapping[str, Any] | None = None,
        pipeline_properties: Mapping[str, Any] | None = None,
        cache_dir: str | os.PathLike[str] | None = None,
        decoder_cache_dir: str | os.PathLike[str] | None = None,
        generation_config_overrides: Mapping[str, Any] | None = None,
        speaker_embedding: Any = None,
        ref_codec_ids: Any = None,
        prepare: bool = True,
        local_genai: bool = True,
        genai_root: str | os.PathLike[str] | None = None,
        pipeline_factory: Callable[..., Any] | None = None,
        decoder_factory: Callable[..., Any] | None = None,
    ) -> None:
        if native_chunk_frames not in (2, 4, 8):
            raise ValueError("native_chunk_frames must be 2, 4 or 8")
        if chunk_frames not in (4, 8):
            raise ValueError("chunk_frames must be 4 or 8")
        if left_context_frames not in (96, 128):
            raise ValueError("left_context_frames must be 96 or 128")
        if right_context_frames not in (0, 2):
            raise ValueError("right_context_frames must be 0 or 2")
        if queue_maxsize <= 0:
            raise ValueError("queue_maxsize must be positive")
        if native_chunk_frames > queue_maxsize:
            raise ValueError("native_chunk_frames must not exceed queue_maxsize")
        if (speaker_embedding is None) != (ref_codec_ids is None):
            raise ValueError("speaker_embedding and ref_codec_ids must be supplied together")

        init_started = time.perf_counter()
        meta = json.loads(REFERENCE_META.read_text(encoding="utf-8")) if REFERENCE_META.exists() else {}
        self.model_dir = Path(model_dir).resolve()
        self.device = device.upper()
        self.decoder_device = decoder_device.upper()
        default_reference_audio = Path(meta.get("audio", DEFAULT_REFERENCE_AUDIO))
        if not default_reference_audio.is_absolute():
            default_reference_audio = (ROOT / default_reference_audio).resolve()
        self._default_reference_audio = default_reference_audio
        reference_audio_explicit = reference_audio is not None
        self._reference_audio_explicit = reference_audio_explicit
        self._reference_text_explicit = reference_text is not None
        self._reference_meta_audio = default_reference_audio
        self._reference_meta_text = meta.get("text", DEFAULT_REFERENCE_TEXT)
        self._reference_meta_signature = (
            _file_change_signature(REFERENCE_META) if REFERENCE_META.exists() else None
        )
        self.reference_audio = Path(reference_audio or default_reference_audio)
        if not self.reference_audio.is_absolute():
            self.reference_audio = (ROOT / self.reference_audio).resolve()
        else:
            self.reference_audio = self.reference_audio.resolve()
        same_reference_path = os.path.normcase(os.path.abspath(self.reference_audio)) == os.path.normcase(
            os.path.abspath(default_reference_audio)
        )
        if reference_audio_explicit and not same_reference_path:
            if reference_text is None or not reference_text.strip():
                raise ValueError(
                    "a custom reference_audio must be supplied with its exact reference_text "
                    "before the TTS model is loaded"
                )
            self.reference_text = reference_text
        else:
            self.reference_text = (
                reference_text
                if reference_text is not None
                else self._reference_meta_text
            )
        self.language = language
        self.seed = seed
        self.max_new_tokens = max_new_tokens
        self.native_chunk_frames = native_chunk_frames
        self.chunk_frames = chunk_frames
        self.left_context_frames = left_context_frames
        self.right_context_frames = right_context_frames
        self.queue_maxsize = queue_maxsize
        self.decoder_static_length = decoder_static_length
        self.decoder_properties = deepcopy(dict(decoder_properties or {}))
        self.pipeline_properties = deepcopy(dict(pipeline_properties or {}))
        self.cache_dir = Path(cache_dir or ROOT / "benchmark" / "ov_cache" / self.device.lower())
        self.decoder_cache_dir = Path(
            decoder_cache_dir or ROOT / "benchmark" / "ov_cache" / self.decoder_device.lower()
        )
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.decoder_cache_dir.mkdir(parents=True, exist_ok=True)
        if "CACHE_DIR" not in self.pipeline_properties:
            self.pipeline_properties["CACHE_DIR"] = str(self.cache_dir)
        if "CACHE_DIR" not in self.decoder_properties:
            self.decoder_properties["CACHE_DIR"] = str(self.decoder_cache_dir)
        self.generation_config_overrides = deepcopy(dict(generation_config_overrides or {}))
        self._provided_speaker = (
            _coerce_ov_tensor(speaker_embedding) if speaker_embedding is not None else None
        )
        self._provided_ref_codes = (
            _coerce_ov_tensor(ref_codec_ids) if ref_codec_ids is not None else None
        )
        self._pipeline_factory = pipeline_factory
        self._decoder_factory = decoder_factory
        self._local_genai = local_genai
        if genai_root is None:
            self._genai_import_parent: Path | None = None
            self.genai_package_dir: Path | None = None
        else:
            self._genai_import_parent, self.genai_package_dir = self._resolve_genai_root(
                genai_root
            )
            self._reject_loaded_genai_conflict(self.genai_package_dir)
        self._request_lock = threading.Lock()
        self._prepare_lock = threading.Lock()
        self._pipe_use_lock = threading.RLock()
        self._pipe: Any = None
        self._pipeline_identity: str | None = None
        self._voice_key: str | None = None
        self._voice_artifacts: _VoiceArtifacts | None = None
        self._voice_cache_generation = -1
        self._decoder: Any = None
        self._decoder_reference_frames: int | None = None
        self._decoder_voice_key: str | None = None
        self._decoder_lock = threading.Lock()

        pipeline_started = time.perf_counter()
        snapshot = self._pipeline_state_snapshot()
        self._pipeline_identity = self._pipeline_identity_from_snapshot(snapshot)
        self._pipe = self._instantiate_pipeline()
        self.pipeline_init_seconds = time.perf_counter() - pipeline_started

        self.prepare_voice_seconds = 0.0
        self.prepare_voice_initial_seconds = 0.0
        self.prepare_voice_cache_hit = False
        if prepare:
            preparation = self.prepare_voice()
            self.prepare_voice_seconds = preparation.resolve_seconds
            self.prepare_voice_initial_seconds = preparation.initial_prepare_seconds
            self.prepare_voice_cache_hit = preparation.cache_hit
            self._ensure_decoder(preparation.ref_codec_ids, self._voice_key)
        else:
            self.decoder_init_seconds = 0.0
        self.init_seconds = time.perf_counter() - init_started

    @staticmethod
    def _resolve_genai_root(
        genai_root: str | os.PathLike[str],
    ) -> tuple[Path, Path]:
        requested = Path(genai_root).expanduser()
        if not requested.is_absolute():
            requested = (ROOT / requested).resolve()
        else:
            requested = requested.resolve()

        candidates = (
            requested,
            requested / "openvino_genai",
        )
        for package_dir in candidates:
            if (package_dir / "__init__.py").is_file():
                if package_dir.name != "openvino_genai":
                    continue
                return package_dir.parent, package_dir.resolve()
        raise GenAIBackendError(
            f"genai_root={requested} is not an importable openvino_genai package. "
            "Pass the directory containing openvino_genai (for example "
            "runs/tts-npu-20261114/genai-build-msvc-deps) or that package directory itself."
        )

    @staticmethod
    def _loaded_genai_module(package_dir: Path) -> Any:
        module = sys.modules.get("openvino_genai")
        if module is None:
            return None
        module_file = getattr(module, "__file__", None)
        if module_file is None:
            raise GenAIBackendError(
                "openvino_genai is already loaded but its source package is unknown; "
                "restart the process and set genai_root before importing it"
            )
        loaded_dir = Path(module_file).resolve().parent
        if loaded_dir != package_dir.resolve():
            raise GenAIBackendError(
                "openvino_genai was already imported from "
                f"{loaded_dir}, so genai_root={package_dir} cannot take effect in this "
                "process. genai_root must be supplied before the first openvino_genai "
                "import; restart the process with the requested package."
            )
        return module

    @classmethod
    def _reject_loaded_genai_conflict(cls, package_dir: Path) -> None:
        cls._loaded_genai_module(package_dir)

    @staticmethod
    def _prepare_genai_dll_paths() -> None:
        try:
            import openvino as ov
        except ImportError as exc:
            raise GenAIBackendError(
                "OpenVINO must be importable before selecting a streaming GenAI package"
            ) from exc
        openvino_dir = Path(ov.__file__).resolve().parent
        site_packages = openvino_dir.parent
        runtime_libs = openvino_dir / "libs"
        if runtime_libs.is_dir():
            os.environ["PATH"] = str(runtime_libs) + os.pathsep + os.environ.get("PATH", "")
            if hasattr(os, "add_dll_directory"):
                os.add_dll_directory(str(runtime_libs))
        tokenizers_dll = (
            site_packages / "openvino_tokenizers" / "lib" / "openvino_tokenizers.dll"
        )
        if tokenizers_dll.is_file():
            os.environ["OPENVINO_TOKENIZERS_PATH_GENAI"] = str(tokenizers_dll)

    def _load_explicit_genai(self) -> Any:
        assert self.genai_package_dir is not None
        assert self._genai_import_parent is not None
        loaded = self._loaded_genai_module(self.genai_package_dir)
        if loaded is not None:
            return loaded
        self._prepare_genai_dll_paths()
        sys.path.insert(0, str(self._genai_import_parent))
        try:
            module = importlib.import_module("openvino_genai")
        except Exception as exc:
            raise GenAIBackendError(
                f"failed to import streaming openvino_genai from {self.genai_package_dir}: {exc}"
            ) from exc
        return self._loaded_genai_module(self.genai_package_dir) or module

    def _require_streaming_pipeline(self, pipe: Any) -> None:
        if callable(getattr(pipe, "generate_codec_stream", None)):
            return
        module = sys.modules.get("openvino_genai")
        source = getattr(module, "__file__", None) or "custom pipeline"
        raise NativeStreamingUnavailable(
            f"loaded openvino_genai from {source} has no generate_codec_stream. "
            "The default runtime/openvino_genai is the retained legacy production binary. "
            "In a fresh process, pass genai_root='runs/tts-npu-20261114/"
            "genai-build-msvc-deps' before openvino_genai is first imported."
        )

    def _pipeline_state_snapshot(self) -> dict[str, Any]:
        model_dir = Path(self.model_dir).expanduser().resolve()
        return {
            "model_dir": os.path.normcase(os.path.abspath(model_dir)),
            "device": str(self.device).upper(),
            "pipeline_properties": deepcopy(self.pipeline_properties),
            "model_fingerprint": self._model_fingerprint(model_dir),
        }

    @staticmethod
    def _pipeline_identity_from_snapshot(snapshot: Mapping[str, Any]) -> str:
        return _json_fingerprint(snapshot)

    def _instantiate_pipeline(self) -> Any:
        if self._pipeline_factory is not None:
            pipe = self._pipeline_factory(self)
        else:
            if self.genai_package_dir is not None:
                genai = self._load_explicit_genai()
            else:
                if self._local_genai:
                    from synthesize_ov import setup_local_genai

                    try:
                        setup_local_genai()
                    except SystemExit as exc:
                        raise GenAIBackendError(str(exc)) from exc
                genai = importlib.import_module("openvino_genai")
            pipe = genai.Text2SpeechPipeline(
                str(Path(self.model_dir).expanduser().resolve()),
                str(self.device).upper(),
                **deepcopy(self.pipeline_properties),
            )
        self._require_streaming_pipeline(pipe)
        return pipe

    def _invalidate_voice_runtime(self) -> None:
        self._voice_key = None
        self._voice_artifacts = None
        self._voice_cache_generation = -1
        self._decoder = None
        self._decoder_reference_frames = None
        self._decoder_voice_key = None

    def _ensure_current_pipeline(self) -> tuple[str, dict[str, Any]]:
        """Rebuild before any voice work when compilation identity changed."""

        while True:
            snapshot = self._pipeline_state_snapshot()
            identity = self._pipeline_identity_from_snapshot(snapshot)
            if self._pipe is not None and identity == self._pipeline_identity:
                return identity, snapshot

            # The old pipeline must never prepare artifacts for the new
            # identity.  Drop every derived object before constructing it.
            self._pipe = None
            self._pipeline_identity = None
            self._invalidate_voice_runtime()
            pipeline_started = time.perf_counter()
            candidate = self._instantiate_pipeline()
            current_snapshot = self._pipeline_state_snapshot()
            current_identity = self._pipeline_identity_from_snapshot(current_snapshot)
            if current_identity != identity:
                # A model/config mutation raced the constructor.  The object
                # just built is already stale, so discard it and try again.
                candidate = None
                continue
            self._pipe = candidate
            self._pipeline_identity = identity
            self.pipeline_init_seconds = time.perf_counter() - pipeline_started
            return identity, current_snapshot

    def _ensure_decoder(self, ref_codec_ids: Any, voice_key: str | None = None) -> Any:
        reference_frames = len(_codes_array(ref_codec_ids))
        identity = _json_fingerprint({
            "voice_key": voice_key,
            "model_dir": str(Path(self.model_dir).expanduser().resolve()),
            "decoder_device": self.decoder_device,
            "decoder_cache_dir": str(Path(self.decoder_cache_dir).expanduser().resolve()),
            "decoder_properties": self.decoder_properties,
            "decoder_static_length": self.decoder_static_length,
            "chunk_frames": self.chunk_frames,
            "left_context_frames": self.left_context_frames,
            "right_context_frames": self.right_context_frames,
            "reference_frames": reference_frames,
        })
        with self._decoder_lock:
            if self._decoder is not None and self._decoder_voice_key == identity:
                return self._decoder
            decoder_started = time.perf_counter()
            if self._decoder_factory is not None:
                decoder = self._decoder_factory(self)
            else:
                decoder = _OVCodecDecoder(
                    self.model_dir / "openvino_codec_decoder.xml",
                    self.decoder_device,
                    left_context_frames=self.left_context_frames,
                    chunk_frames=self.chunk_frames,
                    reference_frames=reference_frames,
                    right_context_frames=self.right_context_frames,
                    static_length=self.decoder_static_length,
                    properties=self.decoder_properties,
                )
            self._decoder = decoder
            self._decoder_reference_frames = reference_frames
            self._decoder_voice_key = identity
            self.decoder_init_seconds = time.perf_counter() - decoder_started
            return decoder

    def _file_sha256(self, path: Path) -> str:
        # Reference clips are small.  Hashing them on every lookup avoids the
        # mtime/size aliasing failure while leaving the multi-gigabyte model
        # on the metadata-only path below.
        return _sha256_file(Path(path))

    def _model_fingerprint(self, model_dir: Path | None = None) -> str:
        model_dir = Path(model_dir or self.model_dir).expanduser().resolve()
        excluded: list[Path] = []
        for candidate in (self.cache_dir, self.decoder_cache_dir):
            try:
                excluded.append(Path(candidate).expanduser().resolve())
            except (OSError, RuntimeError):
                pass

        entries: list[tuple[str, tuple[int | None, ...]]] = []
        if not model_dir.exists():
            return _json_fingerprint([])
        paths = sorted(model_dir.rglob("*"))
        for path in sorted(paths):
            if not path.is_file():
                continue
            if any(path.is_relative_to(directory) for directory in excluded):
                continue
            entries.append(
                (
                    str(path.relative_to(model_dir)),
                    _file_change_signature(path),
                )
            )
        return _json_fingerprint(entries)

    def _voice_cache_key(self, pipeline_identity: str | None = None) -> str:
        self._refresh_default_reference()
        if not self.reference_audio.is_file():
            raise FileNotFoundError(self.reference_audio)
        if (
            os.path.normcase(os.path.abspath(self.reference_audio))
            != os.path.normcase(os.path.abspath(self._default_reference_audio))
            and (self.reference_text is None or not str(self.reference_text).strip())
        ):
            raise ValueError(
                "a custom reference_audio requires its exact reference_text; "
                "the default transcript cannot be reused"
            )
        provided = None
        if self._provided_speaker is not None:
            speaker = _own_array(self._provided_speaker, np.float32)
            codes = _codes_array(self._provided_ref_codes)
            provided = {
                "speaker_shape": list(speaker.shape),
                "speaker_sha256": hashlib.sha256(speaker.tobytes()).hexdigest(),
                "codes_shape": list(codes.shape),
                "codes_sha256": hashlib.sha256(codes.tobytes()).hexdigest(),
            }
        if pipeline_identity is None:
            snapshot = self._pipeline_state_snapshot()
            pipeline_identity = self._pipeline_identity_from_snapshot(snapshot)
        return _json_fingerprint(
            {
                "reference_audio_sha256": self._file_sha256(self.reference_audio),
                "reference_text": self.reference_text,
                "reference_meta_signature": self._reference_meta_signature,
                "pipeline_identity": pipeline_identity,
                "language": self.language,
                "generation_config_overrides": self.generation_config_overrides,
                "decoder_device": self.decoder_device,
                "decoder_static_length": self.decoder_static_length,
                "decoder_properties": self.decoder_properties,
                "provided_artifacts": provided,
            }
        )

    def _refresh_default_reference(self) -> None:
        """Reload the default reference pair when reference.json changes."""

        signature = _file_change_signature(REFERENCE_META) if REFERENCE_META.exists() else None
        if signature == self._reference_meta_signature:
            return
        meta = (
            json.loads(REFERENCE_META.read_text(encoding="utf-8"))
            if REFERENCE_META.exists()
            else {}
        )
        self._reference_meta_signature = signature
        default_audio = Path(meta.get("audio", DEFAULT_REFERENCE_AUDIO))
        if not default_audio.is_absolute():
            default_audio = (ROOT / default_audio).resolve()
        self._default_reference_audio = default_audio
        self._reference_meta_audio = default_audio
        self._reference_meta_text = meta.get("text", DEFAULT_REFERENCE_TEXT)
        if not self._reference_audio_explicit:
            self.reference_audio = default_audio.resolve()
        if not self._reference_text_explicit:
            self.reference_text = self._reference_meta_text

    def _load_reference_tensor(self) -> Any:
        import openvino as ov
        import soundfile as sf
        from scipy.signal import resample_poly

        audio, sample_rate = sf.read(self.reference_audio, dtype="float32", always_2d=False)
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        if sample_rate != TARGET_SAMPLE_RATE:
            audio = resample_poly(audio, TARGET_SAMPLE_RATE, sample_rate)
        audio = np.ascontiguousarray(audio, dtype=np.float32).reshape(-1)
        if audio.size == 0 or not np.isfinite(audio).all():
            raise ValueError("reference audio is empty or contains non-finite values")
        return ov.Tensor(audio)

    def _base_generation_config(self) -> Any:
        config = self._pipe.get_generation_config()
        for key, value in self.generation_config_overrides.items():
            setattr(config, key, value)
        return config

    def prepare_voice(self) -> VoicePreparationReport:
        """Resolve and cache clone artifacts without producing stream audio."""

        if self._request_lock.locked():
            raise StreamingSessionBusy(
                "prepare_voice cannot run while a streaming request is active"
            )
        with self._prepare_lock:
            # A generation may have started while this call waited for the
            # preparation lock.  Do not wait for its pipe lock in that case.
            if self._request_lock.locked():
                raise StreamingSessionBusy(
                    "prepare_voice cannot run while a streaming request is active"
                )
            with self._pipe_use_lock:
                return self._prepare_voice_internal()

    def _prepare_voice_internal(self) -> VoicePreparationReport:
        """Prepare voice artifacts while the caller owns both state locks."""

        started = time.perf_counter()

        def report(artifact: _VoiceArtifacts, cache_hit: bool) -> VoicePreparationReport:
            # Reports are public values.  Give every caller an independent
            # OpenVINO tensor so neither a caller nor another instance can
            # mutate the shared cache entry.
            speaker = _coerce_ov_tensor(artifact.speaker_embedding)
            codes = _coerce_ov_tensor(artifact.ref_codec_ids)
            return VoicePreparationReport(
                cache_hit=cache_hit,
                source=artifact.source,
                resolve_seconds=time.perf_counter() - started,
                initial_prepare_seconds=artifact.initial_prepare_seconds,
                speaker_embedding=speaker,
                ref_codec_ids=codes,
            )

        while True:
            pipeline_identity, _ = self._ensure_current_pipeline()
            key = self._voice_cache_key(pipeline_identity)

            with _VOICE_CACHE_LOCK:
                generation = _VOICE_CACHE_GENERATION
                if self._voice_cache_generation != generation:
                    self._voice_key = None
                    self._voice_artifacts = None
                    self._voice_cache_generation = -1
                if (
                    self._voice_key == key
                    and self._voice_artifacts is not None
                    and self._voice_cache_generation == generation
                ):
                    artifact = self._voice_artifacts
                    cache_hit = True
                else:
                    artifact = _VOICE_CACHE.get(key)
                    cache_hit = artifact is not None
                    if artifact is not None:
                        _VOICE_CACHE.move_to_end(key)

            if artifact is not None:
                with _VOICE_CACHE_LOCK:
                    if generation != _VOICE_CACHE_GENERATION:
                        continue
                self._voice_key = key
                self._voice_artifacts = artifact
                self._voice_cache_generation = generation
                return report(artifact, cache_hit)

            prepare_started = time.perf_counter()
            if self._provided_speaker is not None:
                artifact = _VoiceArtifacts(
                    _coerce_ov_tensor(self._provided_speaker),
                    _coerce_ov_tensor(self._provided_ref_codes),
                    "provided",
                    time.perf_counter() - prepare_started,
                )
            else:
                prepare_reference = getattr(self._pipe, "prepare_reference", None)
                if not callable(prepare_reference):
                    raise NativeStreamingUnavailable(
                        "loaded openvino_genai has no prepare_reference(ref_audio); "
                        "refusing to initialize the clone cache with a full generate call"
                    )
                prepared = prepare_reference(self._load_reference_tensor())
                try:
                    speaker, ref_codes = prepared
                except (TypeError, ValueError) as exc:
                    raise RuntimeError(
                        "prepare_reference must return (speaker_embedding, ref_codec_ids)"
                    ) from exc
                if speaker is None or ref_codes is None:
                    raise RuntimeError("prepare_reference returned empty clone artifacts")
                artifact = _VoiceArtifacts(
                    _coerce_ov_tensor(speaker),
                    _coerce_ov_tensor(ref_codes),
                    "prepare_reference",
                    time.perf_counter() - prepare_started,
                )

            # A model/config/reference mutation during preparation makes this
            # artifact belong to a stale identity.  Never publish it under the
            # newer key; rebuild and prepare again instead.
            current_snapshot = self._pipeline_state_snapshot()
            current_identity = self._pipeline_identity_from_snapshot(current_snapshot)
            current_key = self._voice_cache_key(current_identity)
            if current_identity != pipeline_identity or current_key != key:
                continue

            with _VOICE_CACHE_LOCK:
                if generation != _VOICE_CACHE_GENERATION:
                    continue
                _VOICE_CACHE[key] = artifact
                _VOICE_CACHE.move_to_end(key)
                while len(_VOICE_CACHE) > _VOICE_CACHE_CAPACITY:
                    _VOICE_CACHE.popitem(last=False)
            self._voice_key = key
            self._voice_artifacts = artifact
            self._voice_cache_generation = generation
            return report(artifact, False)

    def _request_generation_config(
        self, language: str | None, seed: int | None, max_new_tokens: int | None
    ) -> Any:
        config = self._base_generation_config()
        config.language = language if language is not None else self.language
        effective_seed = seed if seed is not None else self.seed
        if effective_seed is not None:
            config.rng_seed = int(effective_seed)
        effective_tokens = max_new_tokens if max_new_tokens is not None else self.max_new_tokens
        if effective_tokens is None:
            effective_tokens = self.generation_config_overrides.get("max_new_tokens", 256)
        try:
            effective_tokens = int(effective_tokens)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("max_new_tokens must be a positive integer") from exc
        if effective_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        roles = self.pipeline_properties.get("MODEL_PROPERTIES", {})
        talker = roles.get("talker_model", {}) if isinstance(roles, Mapping) else {}
        talker_device = (
            str(talker.get("TTS_DEVICE", self.device)).upper()
            if isinstance(talker, Mapping)
            else str(self.device).upper()
        )
        if talker_device.startswith("NPU") and effective_tokens > 256:
            raise ValueError(
                "NPU max_new_tokens exceeds the validated cap of 256; no audio was delivered"
            )
        config.max_new_tokens = effective_tokens
        config.ref_text = self.reference_text
        return config

    def generate_stream(
        self,
        text: str,
        on_pcm: Callable[[np.ndarray], Any],
        *,
        language: str | None = None,
        seed: int | None = None,
        max_new_tokens: int | None = None,
    ) -> StreamingTTSResult:
        """Stream native codec frames and decoded 24 kHz mono float32 PCM.

        ``on_pcm`` receives contiguous ``numpy.float32`` arrays.  Returning
        ``False`` cancels generation.  Data already passed to the callback
        cannot be retracted; failures report how many samples were delivered.
        """

        if not isinstance(text, str) or not text:
            raise ValueError("text must be a non-empty string")
        if not callable(on_pcm):
            raise TypeError("on_pcm must be callable")
        if not self._request_lock.acquire(blocking=False):
            raise StreamingSessionBusy("a streaming request is already running on this instance")

        try:
            # Lock order is always prepare -> pipe.  The public prepare_voice
            # rejects calls while _request_lock is held, so a callback cannot
            # re-enter and wait on either lock held by this generation.
            with self._prepare_lock, self._pipe_use_lock:
                self._ensure_current_pipeline()
                native = getattr(self._pipe, "generate_codec_stream", None)
                if not callable(native):
                    raise NativeStreamingUnavailable(
                        "loaded openvino_genai has no generate_codec_stream; refusing to "
                        "emulate streaming with the non-streaming generate() API"
                    )

                # Validate the final generation limit before preparing voice
                # work, decoding frames, or invoking on_pcm.
                config = self._request_generation_config(language, seed, max_new_tokens)
                total_started = time.perf_counter()
                cancel_event = threading.Event()
                frame_queue = _FrameQueue(self.queue_maxsize)
                native_frames = 0
                native_seconds = 0.0
                first_code_seconds: float | None = None
                native_error: BaseException | None = None
                native_result: Any = None
                preparation = self._prepare_voice_internal()
                decoder = self._ensure_decoder(preparation.ref_codec_ids, self._voice_key)
                reference_codes = _codes_array(preparation.ref_codec_ids)
                config.ref_codec_ids = preparation.ref_codec_ids
                started_at = time.perf_counter()
                pump = _DecoderPump(
                    frame_queue=frame_queue,
                    decoder=decoder,
                    on_pcm=on_pcm,
                    cancel_event=cancel_event,
                    chunk_frames=self.chunk_frames,
                    left_context_frames=self.left_context_frames,
                    right_context_frames=self.right_context_frames,
                    reference_codes=reference_codes,
                    started_at=started_at,
                )
                pump.start()

                def codec_callback(tensor: Any) -> bool:
                    nonlocal native_frames, first_code_seconds
                    if cancel_event.is_set():
                        return False
                    try:
                        codes = _as_codes(tensor)
                        if len(codes) == 0:
                            return True
                        native_frames += len(codes)
                        if first_code_seconds is None:
                            first_code_seconds = time.perf_counter() - started_at
                        return frame_queue.push(codes)
                    except BaseException as exc:
                        cancel_event.set()
                        if pump.failure is None:
                            pump.failure = _PumpFailure("code_callback", exc, 0)
                        return False

                native_started = time.perf_counter()
                try:
                    native_result = native(
                        text,
                        preparation.speaker_embedding,
                        config,
                        codec_callback,
                        self.native_chunk_frames,
                    )
                except BaseException as exc:
                    native_error = exc
                    cancel_event.set()
                    frame_queue.abort()
                finally:
                    native_seconds = time.perf_counter() - native_started
                    if native_error is None and not cancel_event.is_set():
                        frame_queue.close()
                    else:
                        frame_queue.abort()
                    pump.join()
        finally:
            self._request_lock.release()

        failure = pump.failure
        error_stage: str | None = None
        error_type: str | None = None
        error_description: str | None = None
        if failure is not None:
            error_stage = failure.stage
            error_type = type(failure.error).__name__
            error_description = (
                f"{failure.stage} failed after {pump.emitted_samples} delivered samples; "
                f"failed block had {failure.failed_chunk_samples} samples: {failure.error}"
            )
        elif native_error is not None:
            error_stage = "native"
            error_type = type(native_error).__name__
            error_description = (
                f"native streaming failed after {pump.emitted_samples} delivered samples: "
                f"{native_error}"
            )
        else:
            native_reported_error = getattr(native_result, "error", None)
            native_status = str(getattr(native_result, "status", "")).lower()
            if native_reported_error is not None or native_status == "error":
                error_stage = "native"
                error_type = type(native_reported_error).__name__ if native_reported_error else "NativeGenerationError"
                error_description = str(native_reported_error or "native generation reported error")

        stop_reason = str(
            getattr(
                native_result,
                "stop_reason",
                "cancelled" if cancel_event.is_set() else "unknown",
            )
        )
        result_frames = getattr(native_result, "generated_frames", None)
        generated_frames = int(result_frames) if result_frames is not None else native_frames
        native_cancelled = bool(getattr(native_result, "cancelled", False))
        cancelled = cancel_event.is_set() or native_cancelled or stop_reason.lower() == "cancelled"
        if error_description is not None:
            status = "error"
            stop_reason = "error"
        elif cancelled:
            status = "cancelled"
            stop_reason = "cancelled"
        elif stop_reason.lower() == "eos":
            status = "ok"
        else:
            status = "incomplete"
        return StreamingTTSResult(
            stop_reason=stop_reason,
            generated_frames=generated_frames,
            emitted_samples=pump.emitted_samples,
            decoded_chunks=pump.decoded_chunks,
            cancelled=cancelled,
            native_seconds=native_seconds,
            decode_seconds=pump.decode_seconds,
            total_seconds=time.perf_counter() - total_started,
            first_code_seconds=first_code_seconds,
            first_pcm_seconds=pump.first_pcm_seconds,
            voice_cache_hit=preparation.cache_hit,
            voice_prepare_seconds=preparation.resolve_seconds,
            status=status,
            error=error_description,
            error_stage=error_stage,
            error_type=error_type,
            acknowledged_samples=pump.acknowledged_samples,
        )

