"""24 kHz mono float32 playback through the Windows waveOut engine.

The caller chooses an output device explicitly.  Submitted buffers are copied
and kept alive until the driver marks them complete.  Playback continuity is
proven from driver-reported playback positions rather than from wall-clock
assumptions:

- before and after every successful waveOutWrite the reported sample position
  is compared with the number of samples submitted before that block; a
  position beyond it is a real underrun interval;
- the monitor notices a drained queue while input is still being produced and
  records an uncertain interval, so short stalls cannot be hidden;
- the first-audible sample is timed from a position query carried out after
  the crossing was observed, giving a conservative upper bound.

finish() returns a report whose continuity_proven is true only when the
device reports sample-accurate positions, the driver drained every submitted
sample, no underrun or uncertain interval was observed, and the monitor
recorded no error.  A blocking native driver call can still delay hardware;
finish() returns an explicit timeout error instead of hanging.
"""
from __future__ import annotations

import ctypes as ct
import sys
import threading
import time
from ctypes import wintypes as wt
from typing import Any

import numpy as np


WAVECAPS_SAMPLEACCURATE = 0x00000020
MMSYSERR_NOERROR = 0
WAVE_FORMAT_IEEE_FLOAT = 3
CALLBACK_FUNCTION = 0x00030000
WOM_DONE = 0x03BD
WAIT_OBJECT_0 = 0
WAIT_TIMEOUT = 258
TIME_MS = 0x0001
TIME_SAMPLES = 0x0002
TIME_BYTES = 0x0004
WHDR_DONE = 0x00000001


class _WaveFormat(ct.Structure):
    _pack_ = 1
    _fields_ = [("tag", wt.WORD), ("channels", wt.WORD), ("rate", wt.DWORD),
                ("bytes_per_second", wt.DWORD), ("block_align", wt.WORD),
                ("bits", wt.WORD), ("extra_size", wt.WORD)]


class _WaveHeader(ct.Structure):
    _fields_ = [("data", ct.c_void_p), ("length", wt.DWORD),
                ("bytes_recorded", wt.DWORD), ("user", ct.c_size_t),
                ("flags", wt.DWORD), ("loops", wt.DWORD),
                ("next", ct.c_void_p), ("reserved", ct.c_size_t)]


class _Smpte(ct.Structure):
    _fields_ = [("hour", ct.c_ubyte), ("minute", ct.c_ubyte),
                ("second", ct.c_ubyte), ("frame", ct.c_ubyte),
                ("fps", ct.c_ubyte), ("dummy", ct.c_ubyte),
                ("pad", ct.c_ubyte * 2)]


class _TimeValue(ct.Union):
    _fields_ = [("ms", wt.DWORD), ("sample", wt.DWORD), ("bytes", wt.DWORD),
                ("ticks", wt.DWORD), ("smpte", _Smpte)]


class _MMTime(ct.Structure):
    _anonymous_ = ("value",)
    _fields_ = [("type", wt.UINT), ("value", _TimeValue)]


class _WaveCaps(ct.Structure):
    _fields_ = [("manufacturer", wt.WORD), ("product", wt.WORD),
                ("version", wt.DWORD), ("name", wt.WCHAR * 32),
                ("formats", wt.DWORD), ("channels", wt.WORD),
                ("reserved", wt.WORD), ("support", wt.DWORD)]


_WaveOutCallback = ct.WINFUNCTYPE(
    None, wt.HANDLE, wt.UINT, ct.c_size_t, ct.c_size_t, ct.c_size_t)


def _winmm() -> Any:
    if sys.platform != "win32":
        raise RuntimeError("waveOut playback requires Windows")
    lib = ct.WinDLL("winmm")
    lib.waveOutGetNumDevs.restype = wt.UINT
    lib.waveOutGetDevCapsW.argtypes = [ct.c_size_t, ct.POINTER(_WaveCaps), wt.UINT]
    lib.waveOutGetDevCapsW.restype = wt.UINT
    lib.waveOutOpen.argtypes = [ct.POINTER(ct.c_void_p), wt.UINT,
                                ct.POINTER(_WaveFormat), ct.c_size_t,
                                ct.c_size_t, wt.DWORD]
    lib.waveOutOpen.restype = wt.UINT
    for name in ("waveOutPrepareHeader", "waveOutWrite", "waveOutUnprepareHeader"):
        getattr(lib, name).argtypes = [ct.c_void_p, ct.POINTER(_WaveHeader), wt.UINT]
        getattr(lib, name).restype = wt.UINT
    lib.waveOutGetPosition.argtypes = [ct.c_void_p, ct.POINTER(_MMTime), wt.UINT]
    lib.waveOutGetPosition.restype = wt.UINT
    lib.waveOutReset.argtypes = [ct.c_void_p]
    lib.waveOutReset.restype = wt.UINT
    lib.waveOutClose.argtypes = [ct.c_void_p]
    lib.waveOutClose.restype = wt.UINT
    return lib


def _kernel32() -> Any:
    if sys.platform != "win32":
        raise RuntimeError("waveOut playback requires Windows")
    lib = ct.WinDLL("kernel32", use_last_error=True)
    lib.CreateEventW.argtypes = [ct.c_void_p, wt.BOOL, wt.BOOL, wt.LPCWSTR]
    lib.CreateEventW.restype = wt.HANDLE
    lib.SetEvent.argtypes = [wt.HANDLE]
    lib.SetEvent.restype = wt.BOOL
    lib.WaitForSingleObject.argtypes = [wt.HANDLE, wt.DWORD]
    lib.WaitForSingleObject.restype = wt.DWORD
    lib.CloseHandle.argtypes = [wt.HANDLE]
    lib.CloseHandle.restype = wt.BOOL
    return lib


def output_devices() -> list[dict[str, Any]]:
    lib = _winmm()
    devices = []
    count = int(lib.waveOutGetNumDevs())
    for index in range(count):
        caps = _WaveCaps()
        rc = int(lib.waveOutGetDevCapsW(index, ct.byref(caps), ct.sizeof(caps)))
        if rc != MMSYSERR_NOERROR:
            raise RuntimeError(f"waveOutGetDevCapsW({index}) failed: {rc}")
        devices.append({
            "index": index,
            "name": caps.name,
            "channels": int(caps.channels),
            "support_flags": hex(int(caps.support)),
            "sample_accurate": bool(caps.support & WAVECAPS_SAMPLEACCURATE),
        })
    return devices


class PlaybackContinuity:
    """Position-based continuity bookkeeping, independent of the driver ABI."""

    def __init__(self, sample_rate: int) -> None:
        self.sample_rate = int(sample_rate)
        self.submitted = 0
        self.underruns: list[dict[str, Any]] = []
        self.uncertain_events: list[dict[str, Any]] = []
        self.first_audible_interval_ns: tuple[int, int] | None = None
        self.empty_since_ns: int | None = None

    @staticmethod
    def _interval(start_sample: int, end_sample: int, rate: int) -> dict[str, Any]:
        return {
            "start_seconds": start_sample / rate,
            "end_seconds": end_sample / rate,
            "duration_seconds": max(0.0, (end_sample - start_sample) / rate),
            "kind": "position_gap",
        }

    def observe_before_write(self, position: int) -> None:
        """A pre-write position beyond the submitted total is a real gap."""
        if position > self.submitted:
            self.underruns.append(self._interval(self.submitted, position, self.sample_rate))

    def observe_after_write(self, position_before: int, position_after: int) -> None:
        """Detect a gap that opened while prepare/write was in progress."""
        floor = max(self.submitted, min(position_before, position_after))
        if position_after > floor:
            self.underruns.append(self._interval(floor, position_after, self.sample_rate))

    def begin_empty_window(self, elapsed_ns: int, *, input_ended: bool) -> None:
        """Remember when the driver queue ran empty while input was expected."""
        if not input_ended and self.submitted and self.empty_since_ns is None:
            self.empty_since_ns = int(elapsed_ns)

    def end_empty_window(self, elapsed_ns: int) -> None:
        """A queue-empty window before the next block is an audible gap."""
        if self.empty_since_ns is None:
            return
        start = self.empty_since_ns
        self.empty_since_ns = None
        self.underruns.append({
            "start_seconds": start / 1e9,
            "end_seconds": elapsed_ns / 1e9,
            "duration_seconds": max(0.0, (elapsed_ns - start) / 1e9),
            "kind": "queue_empty_window",
        })

    def observe_first_audible(self, target_sample: int,
                              t0_ns: int, position_before: int,
                              t1_ns: int, position_after: int) -> None:
        if self.first_audible_interval_ns is not None:
            return
        if position_before <= target_sample < position_after:
            self.first_audible_interval_ns = (int(t0_ns), int(t1_ns))

    @property
    def underrun_count(self) -> int:
        return len(self.underruns)

    @property
    def uncertain_count(self) -> int:
        return len(self.uncertain_events)


class WindowsPCMPlayer:
    """Asynchronous waveOut consumer for one 24 kHz mono float32 stream."""

    SAMPLE_RATE = 24_000

    def __init__(self, device: int, *, origin_ns: int, poll_seconds: float = 0.002):
        devices = output_devices()
        if device < 0 or device >= len(devices):
            raise ValueError(f"invalid waveOut device {device}; available: {devices}")
        if not 0 < poll_seconds <= 0.05:
            raise ValueError("poll_seconds must be in (0, 0.05]")
        self.device = devices[device]
        self.device_index = int(device)
        self.origin_ns = int(origin_ns)
        self.poll_seconds = float(poll_seconds)
        self._lib = _winmm()
        self._kernel32 = _kernel32()
        self._completion_event = self._kernel32.CreateEventW(
            None, False, False, None)
        if not self._completion_event:
            raise RuntimeError(
                f"CreateEventW failed: {ct.get_last_error()}")
        self._handle = ct.c_void_p()
        fmt = _WaveFormat(WAVE_FORMAT_IEEE_FLOAT, 1, self.SAMPLE_RATE,
                          self.SAMPLE_RATE * 4, 4, 32, 0)
        self._completion_times: dict[int, int] = {}
        self._live_header_ids: set[int] = set()
        self._waveout_callback = _WaveOutCallback(self._on_waveout)
        rc = int(self._lib.waveOutOpen(
            ct.byref(self._handle), int(device), ct.byref(fmt),
            ct.cast(self._waveout_callback, ct.c_void_p).value, 0,
            CALLBACK_FUNCTION))
        if rc != MMSYSERR_NOERROR:
            self._kernel32.CloseHandle(self._completion_event)
            raise RuntimeError(
                f"waveOutOpen device {device} for 24 kHz float32 mono failed: {rc}")
        self._lock = threading.Lock()
        self._buffers: list[tuple[_WaveHeader, Any]] = []
        self._input_ended = False
        self._closed = False
        self._closing = False
        self._waveout_closed = False
        self._event_closed = False
        self._handles_closed = False
        self._close_serial = threading.Lock()
        self._close_errors: list[str] = []
        self._monitor_error: str | None = None
        self._continuity = PlaybackContinuity(self.SAMPLE_RATE)
        self._first_write_ns: int | None = None
        self._last_done_ns: int | None = None
        self._first_audible_sample: int | None = None
        self._last_position: int | None = None
        self._last_position_ns: int | None = None
        self._position_types: set[int] = set()
        self._thread = threading.Thread(
            target=self._monitor, name="waveout-monitor", daemon=True)
        try:
            self._thread.start()
        except BaseException:
            self._lib.waveOutClose(self._handle)
            self._kernel32.CloseHandle(self._completion_event)
            raise

    def _on_waveout(self, _handle: int, message: int,
                    _instance: int, _param1: int, _param2: int) -> None:
        if int(message) == WOM_DONE:
            address = int(_param1)
            if address in self._live_header_ids:
                self._completion_times[address] = time.perf_counter_ns()
        self._kernel32.SetEvent(self._completion_event)

    def _seconds(self, stamp: int | None) -> float | None:
        return None if stamp is None else (stamp - self.origin_ns) / 1e9

    def _check(self, operation: str, rc: int) -> None:
        if int(rc) != MMSYSERR_NOERROR:
            raise RuntimeError(f"{operation} failed: {int(rc)}")

    def _reap_locked(self, wait_seconds: float = 0.0) -> tuple[int | None, int]:
        latest_done_ns: int | None = None
        unknown_completion_count = 0
        callback_deadline = time.perf_counter_ns() + max(0.0, wait_seconds) * 1e9
        remaining = []
        for header, storage in self._buffers:
            if header.flags & WHDR_DONE:
                address = ct.addressof(header)
                completed_ns = self._completion_times.pop(address, None)
                while completed_ns is None and time.perf_counter_ns() < callback_deadline:
                    # WHDR_DONE can be published just before the callback stores
                    # its timestamp.  The callback never takes this lock, so a
                    # short yield lets it publish without widening a race.
                    time.sleep(0)
                    completed_ns = self._completion_times.pop(address, None)
                self._live_header_ids.discard(address)
                if completed_ns is None:
                    unknown_completion_count += 1
                elif latest_done_ns is None or completed_ns > latest_done_ns:
                    latest_done_ns = completed_ns
                rc = int(self._lib.waveOutUnprepareHeader(
                    self._handle, ct.byref(header), ct.sizeof(header)))
                if rc == MMSYSERR_NOERROR:
                    self._last_done_ns = completed_ns or time.perf_counter_ns()
                else:
                    self._close_errors.append(f"waveOutUnprepareHeader failed: {rc}")
                    remaining.append((header, storage))
            else:
                remaining.append((header, storage))
        self._buffers = remaining
        return latest_done_ns, unknown_completion_count

    def _query_position(self) -> tuple[int, int, int]:
        t0 = time.perf_counter_ns()
        value = _MMTime()
        value.type = TIME_SAMPLES
        self._check("waveOutGetPosition", self._lib.waveOutGetPosition(
            self._handle, ct.byref(value), ct.sizeof(value)))
        t1 = time.perf_counter_ns()
        self._position_types.add(int(value.type))
        if value.type == TIME_SAMPLES:
            samples = int(value.sample)
        elif value.type == TIME_BYTES:
            samples = int(value.bytes) // 4
        elif value.type == TIME_MS:
            samples = int(value.ms) * self.SAMPLE_RATE // 1000
        else:
            raise RuntimeError(f"unsupported waveOut position type {value.type}")
        return samples, t0, t1

    def _monitor(self) -> None:
        try:
            while True:
                wait_result = int(self._kernel32.WaitForSingleObject(
                    self._completion_event,
                    max(1, int(round(self.poll_seconds * 1000)))))
                if wait_result not in (WAIT_OBJECT_0, WAIT_TIMEOUT):
                    raise RuntimeError(
                        f"WaitForSingleObject(waveOut completion) failed: {wait_result}")
                with self._lock:
                    latest_done_ns, unknown_completion_count = self._reap_locked(0.005)
                    ended = self._input_ended
                    empty = not self._buffers
                    submitted = self._continuity.submitted
                    if unknown_completion_count:
                        self._continuity.uncertain_events.append({
                            "kind": "completion_timestamp_unavailable",
                            "count": unknown_completion_count,
                            "at_seconds": time.perf_counter_ns() / 1e9,
                        })
                    if empty and not ended and submitted:
                        if latest_done_ns is not None:
                            self._continuity.begin_empty_window(
                                latest_done_ns - self.origin_ns, input_ended=False)
                if ended and empty:
                    break
        except BaseException as exc:  # noqa: BLE001 - reported to the caller
            self._monitor_error = f"{type(exc).__name__}: {exc}"

    def submit(self, pcm: Any, *, first_audible_sample: int | None = None) -> None:
        array = np.asarray(pcm)
        if array.dtype != np.float32 or array.ndim != 1 or not array.size:
            raise ValueError("waveOut requires a non-empty mono float32 PCM block")
        if not np.isfinite(array).all():
            raise ValueError("waveOut PCM must contain only finite samples")
        if first_audible_sample is not None and self._first_audible_sample is None:
            self._first_audible_sample = int(first_audible_sample)
        submit_ns = time.perf_counter_ns()
        raw = np.ascontiguousarray(array, dtype="<f4").tobytes()
        storage = ct.create_string_buffer(raw)
        header = _WaveHeader()
        header.data = ct.addressof(storage)
        header.length = len(raw)
        # Keep the empty-window close, position query, waveOutWrite, and
        # submission accounting in one critical section.  Otherwise the
        # monitor can observe the queue after end_empty_window() but before
        # waveOutWrite() and manufacture a gap that never reached the device.
        with self._lock:
            if self._input_ended or self._closing or self._closed:
                raise RuntimeError("cannot submit after playback input ended")
            if self._monitor_error:
                raise RuntimeError(self._monitor_error)
            # The producer may win the lock race immediately after the last
            # buffer completes.  Reap under the same lock and use the driver
            # callback's completion timestamp, rather than relying on the
            # monitor thread having run first.
            latest_done_ns, unknown_completion_count = self._reap_locked(0.01)
            if unknown_completion_count:
                self._continuity.uncertain_events.append({
                    "kind": "completion_timestamp_unavailable",
                    "count": unknown_completion_count,
                    "at_seconds": submit_ns / 1e9,
                })
            if not self._buffers and latest_done_ns is not None:
                self._continuity.begin_empty_window(
                    latest_done_ns - self.origin_ns, input_ended=False)
            self._continuity.end_empty_window(submit_ns - self.origin_ns)
            position_before, t0, t1 = self._query_position()
            self._continuity.observe_before_write(position_before)
            self._check("waveOutPrepareHeader", self._lib.waveOutPrepareHeader(
                self._handle, ct.byref(header), ct.sizeof(header)))
            header_address = ct.addressof(header)
            self._live_header_ids.add(header_address)
            try:
                self._check("waveOutWrite", self._lib.waveOutWrite(
                    self._handle, ct.byref(header), ct.sizeof(header)))
            except Exception:
                self._live_header_ids.discard(header_address)
                self._lib.waveOutUnprepareHeader(
                    self._handle, ct.byref(header), ct.sizeof(header))
                raise
            if self._first_write_ns is None:
                self._first_write_ns = time.perf_counter_ns()
            self._buffers.append((header, storage))
            self._continuity.submitted += int(array.size)
        position_after, t2, t3 = self._query_position()
        self._continuity.observe_after_write(position_before, position_after)
        self._observe_audible(position_before, t1, position_after, t3)

    def _observe_audible(self, before: int, before_ns: int,
                         after: int, after_ns: int) -> None:
        """Track the first-audible crossing across arbitrary query pairs."""
        target = self._first_audible_sample
        if target is not None and self._continuity.first_audible_interval_ns is None:
            if before <= target < after:
                self._continuity.observe_first_audible(
                    target, before_ns, before, after_ns, after)
            elif self._last_position is not None and self._last_position_ns is not None:
                if self._last_position <= target < before:
                    self._continuity.observe_first_audible(
                        target, self._last_position_ns, self._last_position,
                        before_ns, before)
        self._last_position = after
        self._last_position_ns = after_ns

    def finish(self, timeout_seconds: float = 30.0) -> dict[str, Any]:
        deadline = time.monotonic() + max(0.0, float(timeout_seconds))
        # An empty window that is still open here is the natural tail: the
        # producer finished and the last submitted block already played out.
        # Only windows closed by a later submission are real gaps.
        with self._lock:
            self._input_ended = True
            # The queue being empty at input completion is the natural tail,
            # not an underrun.  Clear it under the same lock the monitor uses,
            # then wake the monitor immediately.
            self._continuity.empty_since_ns = None
        self._kernel32.SetEvent(self._completion_event)
        report: dict[str, Any] | None = None
        try:
            while self._thread.is_alive():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self._monitor_error = self._monitor_error or "playback drain timed out"
                    break
                self._thread.join(min(remaining, 0.1))
            drained = False
            final_position = None
            if not self._thread.is_alive():
                final_position, _, _ = self._query_position()
                if self._last_position is not None and self._last_position_ns is not None:
                    self._observe_audible(
                        self._last_position, self._last_position_ns,
                        final_position, time.perf_counter_ns())
                with self._lock:
                    submitted = self._continuity.submitted
                drained = final_position == submitted
            with self._lock:
                self._reap_locked()
            first = self._continuity.first_audible_interval_ns
            report = {
                "backend": "windows_waveout",
                "device": self.device,
                "device_index": self.device_index,
                "sample_rate": self.SAMPLE_RATE,
                "channels": 1,
                "format": "float32",
                "poll_seconds": self.poll_seconds,
                "completion_notification": "waveOut CALLBACK_FUNCTION",
                "submitted_samples": self._continuity.submitted,
                "final_position_samples": final_position,
                "drained": drained,
                "first_write_seconds": self._seconds(self._first_write_ns),
                "first_audible_interval_seconds": (
                    None if first is None else
                    [self._seconds(first[0]), self._seconds(first[1])]),
                "first_audible_playback_seconds": (
                    None if first is None else self._seconds(first[1])),
                "last_buffer_done_seconds": self._seconds(self._last_done_ns),
                "position_types": sorted(self._position_types),
                "position_sample_accurate": bool(self.device.get("sample_accurate")),
                "underrun_count": self._continuity.underrun_count,
                "total_underrun_seconds": sum(
                    x["duration_seconds"] for x in self._continuity.underruns),
                "underrun_intervals": list(self._continuity.underruns),
                "uncertain_count": self._continuity.uncertain_count,
                "uncertain_events": list(self._continuity.uncertain_events),
                "monitor_error": self._monitor_error,
                "continuity_proven": bool(
                    drained
                    and self.device.get("sample_accurate")
                    and self._position_types == {TIME_SAMPLES}
                    and self._continuity.underrun_count == 0
                    and self._continuity.uncertain_count == 0
                    and self._monitor_error is None),
            }
        finally:
            errors = self.close()
        assert report is not None
        report["close_errors"] = errors
        if errors:
            report["continuity_proven"] = False
        if self._monitor_error:
            raise RuntimeError(self._monitor_error)
        return report

    def close(self) -> list[str]:
        with self._close_serial:
            with self._lock:
                if self._handles_closed:
                    return list(self._close_errors)
                self._closing = True
                self._input_ended = True
            self._kernel32.SetEvent(self._completion_event)
            if self._thread.is_alive():
                self._thread.join(1.0)
            if self._thread.is_alive():
                error = (
                    "waveOut monitor did not stop; handles remain open for "
                    "a later close retry")
                if error not in self._close_errors:
                    self._close_errors.append(error)
                return list(self._close_errors)
            with self._lock:
                if not self._waveout_closed:
                    rc = int(self._lib.waveOutReset(self._handle))
                    if rc != MMSYSERR_NOERROR:
                        self._close_errors.append(f"waveOutReset failed: {rc}")
                    try:
                        self._reap_locked()
                    except Exception as exc:  # noqa: BLE001 - close must report native errors
                        self._close_errors.append(
                            f"buffer reap failed during close: {exc}")
                    rc = int(self._lib.waveOutClose(self._handle))
                    if rc != MMSYSERR_NOERROR:
                        self._close_errors.append(f"waveOutClose failed: {rc}")
                        return list(self._close_errors)
                    self._waveout_closed = True
                    self._closed = True
            if not self._event_closed and not self._kernel32.CloseHandle(
                    self._completion_event):
                self._close_errors.append(
                    f"CloseHandle(completion event) failed: {ct.get_last_error()}")
                return list(self._close_errors)
            self._event_closed = True
            self._handles_closed = True
            return list(self._close_errors)
