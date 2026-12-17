"""Offline tests for waveOut structure layout and continuity bookkeeping."""
import ctypes as ct
import sys
import threading
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import windows_pcm_player as player


class StructureLayoutTests(unittest.TestCase):
    def test_sdk_sizes(self):
        self.assertEqual(ct.sizeof(player._WaveFormat), 18)
        self.assertEqual(ct.sizeof(player._WaveHeader), 48)
        self.assertEqual(ct.sizeof(player._MMTime), 12)


class ContinuityTests(unittest.TestCase):
    def test_continuous_stream_has_no_gap(self):
        continuity = player.PlaybackContinuity(24000)
        for _ in range(5):
            continuity.observe_before_write(continuity.submitted)
            continuity.submitted += 4800
            continuity.observe_after_write(0, 0)
        self.assertEqual(continuity.underrun_count, 0)
        self.assertEqual(continuity.uncertain_count, 0)

    def test_queue_empty_window_is_a_real_gap(self):
        continuity = player.PlaybackContinuity(24000)
        continuity.submitted = 4800
        continuity.begin_empty_window(1_000_000_000, input_ended=False)
        continuity.begin_empty_window(1_001_000_000, input_ended=False)
        self.assertEqual(len(continuity.uncertain_events), 0)
        continuity.end_empty_window(1_200_000_000)
        self.assertAlmostEqual(continuity.underruns[0]["duration_seconds"], 0.2, places=6)
        self.assertEqual(continuity.underrun_count, 1)

    def test_no_window_recorded_when_input_ended(self):
        continuity = player.PlaybackContinuity(24000)
        continuity.submitted = 4800
        continuity.begin_empty_window(1_000_000_000, input_ended=True)
        continuity.end_empty_window(1_300_000_000)
        self.assertEqual(continuity.underrun_count, 0)

    def test_position_beyond_submitted_is_a_gap(self):
        continuity = player.PlaybackContinuity(24000)
        continuity.submitted = 4800
        continuity.observe_before_write(5280)
        self.assertAlmostEqual(continuity.underruns[0]["duration_seconds"], 0.02, places=6)

    def test_first_audible_upper_bound_is_query_end(self):
        continuity = player.PlaybackContinuity(24000)
        continuity.observe_first_audible(10, 100, 5, 900, 20)
        self.assertEqual(continuity.first_audible_interval_ns, (100, 900))

    def test_first_audible_ignores_queries_that_do_not_cross(self):
        continuity = player.PlaybackContinuity(24000)
        continuity.observe_first_audible(100, 100, 0, 900, 50)
        self.assertIsNone(continuity.first_audible_interval_ns)


class SubmitSynchronizationTests(unittest.TestCase):
    def test_submit_keeps_query_write_and_accounting_under_one_lock(self):
        class TrackingLock:
            def __init__(self):
                self.lock = threading.Lock()
                self.depth = 0

            def __enter__(self):
                self.lock.acquire()
                self.depth += 1
                return self

            def __exit__(self, exc_type, exc, traceback):
                self.depth -= 1
                self.lock.release()

        tracker = TrackingLock()
        observed = []

        class FakeLib:
            def waveOutPrepareHeader(self, *_args):
                observed.append(("prepare", tracker.depth))
                return player.MMSYSERR_NOERROR

            def waveOutWrite(self, *_args):
                observed.append(("write", tracker.depth))
                return player.MMSYSERR_NOERROR

            def waveOutUnprepareHeader(self, *_args):
                return player.MMSYSERR_NOERROR

        instance = player.WindowsPCMPlayer.__new__(player.WindowsPCMPlayer)
        instance._lock = tracker
        instance._lib = FakeLib()
        instance._handle = ct.c_void_p()
        instance._buffers = []
        instance._input_ended = False
        instance._closed = False
        instance._closing = False
        instance._monitor_error = None
        instance._continuity = player.PlaybackContinuity(player.WindowsPCMPlayer.SAMPLE_RATE)
        instance._first_write_ns = None
        instance._first_audible_sample = None
        instance._last_position = None
        instance._last_position_ns = None
        instance._completion_times = {}
        instance._live_header_ids = set()
        instance._position_types = set()
        instance.origin_ns = 0

        def query_position():
            observed.append(("query", tracker.depth))
            return 0, 0, 0

        instance._query_position = query_position
        instance.submit(np.ones(4, dtype=np.float32))

        self.assertEqual(
            observed[:3],
            [("query", 1), ("prepare", 1), ("write", 1)],
        )
        self.assertEqual(observed[3:], [("query", 0)])
        self.assertEqual(instance._continuity.submitted, 4)
        self.assertEqual(tracker.depth, 0)

    def test_submit_records_gap_when_completed_buffer_was_not_reaped(self):
        instance = player.WindowsPCMPlayer.__new__(player.WindowsPCMPlayer)
        instance._lock = threading.Lock()
        instance._handle = ct.c_void_p()
        instance._buffers = []
        instance._input_ended = False
        instance._closed = False
        instance._closing = False
        instance._monitor_error = None
        instance._continuity = player.PlaybackContinuity(player.WindowsPCMPlayer.SAMPLE_RATE)
        instance._continuity.submitted = 2400
        instance._first_write_ns = None
        instance._first_audible_sample = None
        instance._last_position = None
        instance._last_position_ns = None
        instance._position_types = set()
        instance.origin_ns = 0
        instance._last_done_ns = None
        header = player._WaveHeader()
        header.flags = player.WHDR_DONE
        instance._buffers = [(header, None)]
        address = ct.addressof(header)
        instance._completion_times = {address: 1_000_000_000}
        instance._live_header_ids = {address}

        class FakeLib:
            def waveOutUnprepareHeader(self, *_args):
                return player.MMSYSERR_NOERROR

            def waveOutPrepareHeader(self, *_args):
                return player.MMSYSERR_NOERROR

            def waveOutWrite(self, *_args):
                return player.MMSYSERR_NOERROR

        instance._lib = FakeLib()
        instance._query_position = lambda: (2400, 0, 0)
        instance.submit(np.ones(4, dtype=np.float32))
        self.assertGreater(instance._continuity.underrun_count, 0)
        self.assertEqual(
            instance._continuity.underruns[0]["kind"], "queue_empty_window")

    def test_submit_fails_closed_when_completion_timestamp_is_missing(self):
        instance = player.WindowsPCMPlayer.__new__(player.WindowsPCMPlayer)
        instance._lock = threading.Lock()
        instance._handle = ct.c_void_p()
        instance._buffers = []
        instance._input_ended = False
        instance._closed = False
        instance._closing = False
        instance._monitor_error = None
        instance._continuity = player.PlaybackContinuity(player.WindowsPCMPlayer.SAMPLE_RATE)
        instance._continuity.submitted = 2400
        instance._first_write_ns = None
        instance._first_audible_sample = None
        instance._last_position = None
        instance._last_position_ns = None
        instance._position_types = set()
        instance.origin_ns = 0
        instance._last_done_ns = None
        instance._completion_times = {}
        instance._live_header_ids = set()
        header = player._WaveHeader()
        header.flags = player.WHDR_DONE
        instance._buffers = [(header, None)]

        class FakeLib:
            def waveOutUnprepareHeader(self, *_args):
                return player.MMSYSERR_NOERROR

            def waveOutPrepareHeader(self, *_args):
                return player.MMSYSERR_NOERROR

            def waveOutWrite(self, *_args):
                return player.MMSYSERR_NOERROR

        instance._lib = FakeLib()
        instance._query_position = lambda: (2400, 0, 0)
        instance.submit(np.ones(4, dtype=np.float32))
        self.assertGreater(instance._continuity.uncertain_count, 0)
        self.assertEqual(
            instance._continuity.uncertain_events[0]["kind"],
            "completion_timestamp_unavailable")


class CloseRetryTests(unittest.TestCase):
    def _instance(self):
        instance = player.WindowsPCMPlayer.__new__(player.WindowsPCMPlayer)
        instance._lock = threading.Lock()
        instance._handle = ct.c_void_p()
        instance._completion_event = ct.c_void_p(1)
        instance._input_ended = False
        instance._closed = False
        instance._closing = False
        instance._waveout_closed = False
        instance._event_closed = False
        instance._handles_closed = False
        instance._close_serial = threading.Lock()
        instance._close_errors = []
        instance._thread = type(
            "Thread", (), {"is_alive": lambda self: False,
                           "join": lambda self, _timeout: None})()
        instance._reap_locked = lambda: (None, 0)
        return instance

    def test_waveout_close_failure_keeps_event_open_for_retry(self):
        instance = self._instance()

        class FakeLib:
            def __init__(self):
                self.close_results = iter([55, player.MMSYSERR_NOERROR])
                self.close_calls = 0

            def waveOutReset(self, _handle):
                return player.MMSYSERR_NOERROR

            def waveOutClose(self, _handle):
                self.close_calls += 1
                return next(self.close_results)

        class FakeKernel32:
            def __init__(self):
                self.set_event_calls = 0
                self.close_handle_calls = 0

            def SetEvent(self, _event):
                self.set_event_calls += 1
                return True

            def CloseHandle(self, _handle):
                self.close_handle_calls += 1
                return True

        instance._lib = FakeLib()
        instance._kernel32 = FakeKernel32()
        first = instance.close()
        self.assertFalse(instance._waveout_closed)
        self.assertFalse(instance._event_closed)
        self.assertFalse(instance._handles_closed)
        self.assertEqual(instance._kernel32.close_handle_calls, 0)
        self.assertTrue(any("waveOutClose failed: 55" in e for e in first))

        instance.close()
        self.assertTrue(instance._waveout_closed)
        self.assertTrue(instance._event_closed)
        self.assertTrue(instance._handles_closed)
        self.assertTrue(instance._closed)
        self.assertEqual(instance._lib.close_calls, 2)
        self.assertEqual(instance._kernel32.close_handle_calls, 1)

    def test_event_close_failure_retries_without_closing_waveout_twice(self):
        instance = self._instance()

        class FakeLib:
            def __init__(self):
                self.close_calls = 0

            def waveOutReset(self, _handle):
                return player.MMSYSERR_NOERROR

            def waveOutClose(self, _handle):
                self.close_calls += 1
                return player.MMSYSERR_NOERROR

        class FakeKernel32:
            def __init__(self):
                self.close_results = iter([False, True])

            def SetEvent(self, _event):
                return True

            def CloseHandle(self, _handle):
                return next(self.close_results)

        instance._lib = FakeLib()
        instance._kernel32 = FakeKernel32()
        first = instance.close()
        self.assertTrue(instance._waveout_closed)
        self.assertFalse(instance._event_closed)
        self.assertFalse(instance._handles_closed)
        self.assertTrue(any("CloseHandle(completion event) failed" in e
                            for e in first))

        instance.close()
        self.assertTrue(instance._event_closed)
        self.assertTrue(instance._handles_closed)
        self.assertEqual(instance._lib.close_calls, 1)


if __name__ == "__main__":
    unittest.main()
