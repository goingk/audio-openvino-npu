"""Offline tests for the streaming benchmark timing and adapter code."""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import queue
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


streaming_bench = load_module(
    "streaming_bench_under_test", HERE / "streaming_bench.py"
)
asr_worker = load_module(
    "streaming_asr_worker_under_test", HERE / "streaming_asr_worker.py"
)


class PacedFakeTTS:
    def generate_stream(self, text, on_pcm, *, language, seed, max_new_tokens):
        first = np.zeros(240, dtype=np.float32)
        second = np.zeros(240, dtype=np.float32)
        second[5:] = 0.1
        assert on_pcm(first) is True
        time.sleep(0.04)
        assert on_pcm(second) is True
        return SimpleNamespace(
            stop_reason="eos",
            generated_frames=7,
            emitted_samples=first.size + second.size,
        )


class NonFiniteFakeTTS:
    def generate_stream(self, text, on_pcm, *, language, seed, max_new_tokens):
        on_pcm(np.asarray([0.0, np.nan], dtype=np.float32))
        return SimpleNamespace(stop_reason="eos", generated_frames=1, emitted_samples=2)


class ReturnedErrorFakeTTS:
    def generate_stream(self, text, on_pcm, *, language, seed, max_new_tokens):
        on_pcm(np.full(240, 0.1, dtype=np.float32))
        return SimpleNamespace(
            stop_reason="error",
            error="runtime failure after stream start",
            generated_frames=1,
            emitted_samples=240,
        )


class WrongSampleCountFakeTTS:
    def generate_stream(self, text, on_pcm, *, language, seed, max_new_tokens):
        on_pcm(np.full(240, 0.1, dtype=np.float32))
        return SimpleNamespace(
            stop_reason="eos",
            generated_frames=1,
            emitted_samples=999,
        )


def passing_asr_run(*, coverage_ratio=0.9):
    return {
        "status": "ok",
        "stop_reason": "eos",
        "rtf": 0.5,
        "sample_frame_match": True,
        "first_audible": {"playback_seconds": 0.4},
        "playback": {"underrun_count": 0},
        "asr": {
            "schedule_interval_seconds": streaming_bench.ASR_INTERVAL_SECONDS,
            "queue_drop_count": 0,
            "coverage_ratio": coverage_ratio,
            "coverage_passed": coverage_ratio >= streaming_bench.ASR_COVERAGE_MIN_RATIO,
            "session_status": "ok",
            "session_summary": {"all_compared_transcripts_match": True},
        },
    }


class ConstructorProbe:
    def __init__(
        self,
        model_dir,
        device,
        *,
        decoder_device="CPU",
        reference_audio=None,
        reference_text=None,
        language="Chinese",
        seed=None,
        max_new_tokens=None,
        native_chunk_frames=4,
        chunk_frames=4,
        left_context_frames=96,
        right_context_frames=2,
        queue_maxsize=32,
        decoder_static_length=None,
        decoder_properties=None,
        pipeline_properties=None,
        cache_dir=None,
        decoder_cache_dir=None,
        generation_config_overrides=None,
        speaker_embedding=None,
        ref_codec_ids=None,
        prepare=True,
        local_genai=True,
        pipeline_factory=None,
        decoder_factory=None,
    ):
        self.args = locals().copy()
        for name, value in self.args.items():
            if name != "self":
                setattr(self, name, value)


class StreamingMeasurementTests(unittest.TestCase):
    def test_gates_reject_truncation_and_incorrect_asr(self):
        run = passing_asr_run()
        run["stop_reason"] = "max_new_tokens"
        self.assertFalse(streaming_bench.realtime_gate([run])["passed"])
        run["stop_reason"] = "eos"
        self.assertTrue(streaming_bench.concurrent_realtime_gate([run])["passed"])
        run["asr"]["coverage_ratio"] = 0.79
        run["asr"]["coverage_passed"] = False
        self.assertFalse(streaming_bench.concurrent_realtime_gate([run])["passed"])
        run["asr"]["coverage_ratio"] = 0.9
        run["asr"]["coverage_passed"] = True
        run["asr"]["session_summary"]["all_compared_transcripts_match"] = False
        self.assertFalse(streaming_bench.concurrent_realtime_gate([run])["passed"])
        run["asr"]["session_summary"]["all_compared_transcripts_match"] = True
        for stop_reason in ("max_new_tokens", "cancelled", "error"):
            with self.subTest(stop_reason=stop_reason):
                run["stop_reason"] = stop_reason
                self.assertFalse(
                    streaming_bench.concurrent_realtime_gate([run])["passed"]
                )

    @unittest.skipUnless(
        streaming_bench.DEFAULT_GENAI_BUILD.exists(),
        "candidate GenAI build is not present",
    )
    def test_candidate_genai_build_is_imported_before_wrapper(self):
        _, setup = streaming_bench.import_streaming_tts(
            {
                "setup_local_genai": True,
                "genai_build_dir": str(streaming_bench.DEFAULT_GENAI_BUILD),
                "streaming_module": "streaming_tts",
            }
        )
        self.assertTrue(setup["native_codec_stream"])
        self.assertIn(
            str(streaming_bench.DEFAULT_GENAI_BUILD / "openvino_genai"),
            setup["candidate_genai_module"],
        )

    def test_request_records_first_audio_frame_samples_and_underrun(self):
        result = streaming_bench.run_streaming_request(
            PacedFakeTTS(),
            text="test",
            language="Chinese",
            seed=1234,
            max_new_tokens=256,
            playback_rate=24_000,
            audible_dbfs=-60.0,
        )
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["audio_samples"], 480)
        self.assertEqual(result["callback_count"], 2)
        self.assertEqual(result["first_block_samples"], 240)
        self.assertEqual(result["first_audible"]["global_sample"], 245)
        self.assertGreaterEqual(result["playback"]["underrun_count"], 1)
        self.assertGreater(result["playback"]["total_underrun_seconds"], 0.0)
        self.assertEqual(result["stop_reason"], "eos")
        self.assertEqual(result["reported_codec_frames"], 7)
        self.assertTrue(result["sample_count_matches_result"])
        self.assertEqual(len(result["pcm_float32_le_sha256"]), 64)
        self.assertEqual(result["blocks"][0]["samples"], 240)
        self.assertGreaterEqual(result["blocks"][1]["arrival_seconds"], 0.03)

    def test_nonfinite_pcm_is_an_explicit_error(self):
        result = streaming_bench.run_streaming_request(
            NonFiniteFakeTTS(),
            text="test",
            language="Chinese",
            seed=1,
            max_new_tokens=2,
            playback_rate=24_000,
            audible_dbfs=-60.0,
        )
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["nonfinite_samples"], 1)
        self.assertIn("non-finite", result["error"])

    def test_returned_error_stop_reason_is_retained_and_not_complete(self):
        result = streaming_bench.run_streaming_request(
            ReturnedErrorFakeTTS(),
            text="test",
            language="Chinese",
            seed=1,
            max_new_tokens=2,
            playback_rate=24_000,
            audible_dbfs=-60.0,
        )
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["stop_reason"], "error")
        self.assertEqual(
            result["result_metadata"]["error"],
            "runtime failure after stream start",
        )
        run = passing_asr_run()
        run.update(
            {
                "stop_reason": result["stop_reason"],
                "rtf": result["rtf"],
                "sample_frame_match": result["sample_frame_match"],
                "first_audible": result["first_audible"],
                "playback": result["playback"],
            }
        )
        self.assertFalse(streaming_bench.concurrent_realtime_gate([run])["passed"])

    def test_sample_mismatch_is_a_gate_failure_not_measurement_status(self):
        result = streaming_bench.run_streaming_request(
            WrongSampleCountFakeTTS(),
            text="test",
            language="Chinese",
            seed=1,
            max_new_tokens=2,
            playback_rate=24_000,
            audible_dbfs=-60.0,
        )
        self.assertEqual(result["status"], "ok")
        self.assertIn("reported 999 samples", result["sample_count_mismatch"])
        self.assertFalse(result["sample_frame_match"])

    def test_parser_rejects_non_24khz_pcm_and_nonfixed_asr_pacing(self):
        worker_args = [
            "--_worker",
            "--candidate",
            "F",
            "--chunk-frames",
            "4",
            "--cache-dir",
            "cache",
            "--report",
            "report.json",
        ]
        parser = streaming_bench.build_worker_parser()
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parser.parse_args([*worker_args, "--playback-rate", "16000"])
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            streaming_bench.build_public_parser().parse_args(
                ["--candidates", "F", "--tag", "probe", "--playback-rate", "16000"]
            )
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parser.parse_args([*worker_args, "--asr-interval", "0.05"])

    def test_run_streaming_request_rejects_non_24khz_pcm(self):
        class MustNotRun:
            def generate_stream(self, *args, **kwargs):
                raise AssertionError("generation ran before playback-rate validation")

        with self.assertRaisesRegex(ValueError, "fixed at 24000"):
            streaming_bench.run_streaming_request(
                MustNotRun(),
                text="test",
                language="Chinese",
                seed=1,
                max_new_tokens=2,
                playback_rate=16_000,
                audible_dbfs=-60.0,
            )

    def test_constructor_maps_first_chunk_and_isolates_caches(self):
        fake_pipeline = SimpleNamespace()
        spec = streaming_bench.normalize_spec(
            "probe",
            {
                "device": "CPU",
                "prepare": False,
                "local_genai": False,
                "pipeline_factory": lambda owner: fake_pipeline,
                "decoder_factory": lambda owner: SimpleNamespace(),
            },
        )
        for chunk_frames in (4, 8):
            with self.subTest(chunk_frames=chunk_frames):
                with tempfile.TemporaryDirectory() as temporary:
                    instance, record = streaming_bench.construct_streaming_tts(
                        ConstructorProbe,
                        spec,
                        chunk_frames=chunk_frames,
                        cache_dir=Path(temporary),
                    )
                    self.assertEqual(instance.chunk_frames, chunk_frames)
                    self.assertEqual(instance.decoder_device, "CPU")
                    self.assertEqual(instance.native_chunk_frames, chunk_frames)
                    self.assertEqual(instance.left_context_frames, 96)
                    self.assertEqual(instance.right_context_frames, 2)
                    self.assertEqual(instance.queue_maxsize, 32)
                    self.assertTrue(str(instance.cache_dir).endswith("pipeline"))
                    self.assertTrue(str(instance.decoder_cache_dir).endswith("decoder"))
                    self.assertEqual(record["mode"], "signature")

    def test_role_candidate_parser_supports_three_component_roles(self):
        identifier, spec = streaming_bench.role_candidate_spec(
            "NNG:talker=NPU,predictor=NPU,decoder=GPU"
        )
        self.assertEqual(identifier, "NNG")
        normalized = streaming_bench.normalize_spec(identifier, spec)
        self.assertEqual(normalized["device"], "NPU")
        self.assertEqual(normalized["devices"]["codec_decoder"], "GPU")

    def test_component_target_devices_do_not_count_as_execution_evidence(self):
        spec = streaming_bench.normalize_spec(
            "probe",
            {
                "device": "NPU",
                "devices": {
                    "talker_model": "NPU",
                    "code_predictor_model": "NPU",
                    "codec_decoder": "GPU",
                },
            },
        )
        perf = {
            "stages": {
                "talker_model(generate)": {"calls": 2, "device": "NPU"},
                "code_predictor_model": {"calls": 3, "device": "NPU"},
            }
        }
        missing = streaming_bench.component_device_evidence(perf, spec)
        self.assertFalse(missing["passed"])
        self.assertIn(
            "actual EXECUTION_DEVICES missing",
            " ".join(missing["errors"]),
        )

        perf["execution_devices"] = {
            "talker_model": ["NPU"],
            "code_predictor_model": ["NPU.0"],
            "code_predictor_prefill2_model": ["NPU.0"],
        }
        verified = streaming_bench.component_device_evidence(perf, spec)
        self.assertTrue(verified["passed"])
        self.assertEqual(
            verified["required_stages"]["talker_model(generate)"][
                "actual_execution_evidence_source"
            ],
            "execution_devices.talker_model",
        )
        self.assertIn(
            "code_predictor_prefill2_model",
            verified["execution_devices_reported"],
        )

        perf["execution_devices"]["code_predictor_model"] = ["GPU.0"]
        mismatch = streaming_bench.component_device_evidence(perf, spec)
        self.assertFalse(mismatch["passed"])
        self.assertIn(
            "actual execution device mismatch",
            " ".join(mismatch["errors"]),
        )

        gpu_spec = streaming_bench.normalize_spec(
            "gpu",
            {
                "device": "GPU",
                "devices": {
                    "talker_model": "GPU",
                    "code_predictor_model": "GPU",
                },
            },
        )
        perf["execution_devices"] = {
            "talker_model": ["GPU.0"],
            "code_predictor_model": ["GPU.0"],
        }
        perf["stages"]["talker_model(generate)"]["device"] = "GPU"
        perf["stages"]["code_predictor_model"]["device"] = "GPU"
        self.assertTrue(
            streaming_bench.component_device_evidence(perf, gpu_spec)["passed"]
        )

        perf["execution_devices"]["code_predictor_model"] = ["GPU.0", "NPU.0"]
        self.assertFalse(
            streaming_bench.component_device_evidence(perf, gpu_spec)["passed"]
        )
        perf["execution_devices"]["code_predictor_model"] = ["GPU.experimental"]
        unknown = streaming_bench.component_device_evidence(perf, gpu_spec)
        self.assertFalse(unknown["passed"])
        self.assertIn(
            "UNKNOWN:GPU.EXPERIMENTAL",
            " ".join(
                unknown["required_stages"]["code_predictor_model"][
                    "actual_execution_device_roots"
                ]
            ),
        )

    @unittest.skipUnless(
        (streaming_bench.ROOT / "runs" / "tts-stream-20261115" / "diagnosis" /
         "native-codec-clean-build.perf.json").is_file(),
        "native codec smoke perf evidence is not present",
    )
    def test_real_native_perf_execution_device_shape(self):
        perf_path = (
            streaming_bench.ROOT
            / "runs"
            / "tts-stream-20261115"
            / "diagnosis"
            / "native-codec-clean-build.perf.json"
        )
        perf = json.loads(perf_path.read_text(encoding="utf-8"))
        spec = streaming_bench.normalize_spec(
            "native-smoke",
            {
                "device": "NPU",
                "devices": {
                    "talker_model": "NPU",
                    "code_predictor_model": "NPU",
                },
            },
        )
        evidence = streaming_bench.component_device_evidence(perf, spec)
        self.assertTrue(evidence["passed"], evidence["errors"])
        self.assertEqual(
            evidence["required_stages"]["code_predictor_model"][
                "actual_execution_device_roots"
            ],
            ["NPU"],
        )

    def test_decoder_execution_device_gate_uses_compiled_model_evidence(self):
        spec = streaming_bench.normalize_spec(
            "probe",
            {"device": "NPU", "devices": {"codec_decoder": "GPU"}},
        )
        actual = {"decoder_execution_devices": {"0": ["GPU"], "8": ["GPU"]}}
        self.assertTrue(
            streaming_bench.decoder_execution_device_gate(actual, spec)["passed"]
        )
        actual["decoder_execution_devices"]["8"] = ["NPU"]
        self.assertFalse(
            streaming_bench.decoder_execution_device_gate(actual, spec)["passed"]
        )

    def test_selection_gate_is_separate_from_measurement_status(self):
        spec = streaming_bench.normalize_spec("probe", {"device": "CPU"})
        report = {
            "status": "ok",
            "warmups": [],
            "baseline_timed": [],
            "asr": {"conditions": []},
            "actual_devices": {},
        }
        gate = streaming_bench.build_selection_gate(report, spec)
        self.assertTrue(gate["measurement_completed"])
        self.assertFalse(gate["passed"])

    def test_selection_requires_real_playback_both_asr_and_review(self):
        spec = streaming_bench.normalize_spec("probe", {"device": "CPU"})
        make_run = lambda r: {"round": r, "playback": {"backend": "windows_waveout", "continuity_proven": True},
                              "first_audible": {"playback_seconds": 0.4}}
        timed = [make_run(r) for r in (0, 1) for _ in range(10)]
        report = {
            "status": "ok", "warmups": [make_run(r) for r in (0, 1) for _ in range(3)],
            "baseline_timed": timed, "actual_devices": {},
            "asr": {"conditions": [{"device": d, "tts_timed": [make_run(r) for r in (0, 1) for _ in range(10)]} for d in ("GPU", "NPU")]},
            "quality_gate": {"passed": True}, "independent_review_gate": {"passed": True},
        }
        with mock.patch.object(streaming_bench, "realtime_gate", return_value={"passed": True}), \
             mock.patch.object(streaming_bench, "concurrent_realtime_gate", return_value={"passed": True}), \
             mock.patch.object(streaming_bench, "tts_component_device_gate", return_value={"passed": True}), \
             mock.patch.object(streaming_bench, "decoder_execution_device_gate", return_value={"passed": True}), \
             mock.patch.object(streaming_bench, "asr_stock_evidence_gate", return_value={"passed": True}):
            self.assertTrue(streaming_bench.build_selection_gate(report, spec)["passed"])
            timed[0]["playback"]["backend"] = "virtual_time_model"
            self.assertFalse(streaming_bench.build_selection_gate(report, spec)["passed"])
            timed[0]["playback"]["backend"] = "windows_waveout"
            report["asr"]["conditions"].pop()
            self.assertFalse(streaming_bench.build_selection_gate(report, spec)["passed"])
            report["asr"]["conditions"].append({"device": "NPU", "tts_timed": [make_run(r) for r in (0, 1) for _ in range(10)]})
            report["independent_review_gate"]["passed"] = False
            self.assertFalse(streaming_bench.build_selection_gate(report, spec)["passed"])

    def test_asr_client_command_uses_isolated_stock_worker(self):
        args = argparse.Namespace(
            asr_python="python.exe",
            asr_model_dir="D:/model",
            asr_sample="D:/sample.wav",
            asr_warmups=2,
            asr_interval=0.1,
        )
        client = streaming_bench.AsrWorkerClient(args, "NPU", Path("D:/work"))
        command = client.command
        self.assertIn("-I", command)
        self.assertIn("--serve", command)
        self.assertEqual(command[command.index("--device") + 1], "NPU")
        self.assertEqual(command[command.index("--warmups") + 1], "2")

    def test_stock_genai_path_is_restricted_to_interpreter_site_packages(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            prefix = root / "prefix"
            package = prefix / "Lib" / "site-packages" / "openvino_genai"
            package.mkdir(parents=True)
            (package / "__init__.py").write_text("", encoding="utf-8")
            fake = SimpleNamespace(__file__=str(package / "__init__.py"))
            record = asr_worker.stock_genai_module_record(
                fake, python_prefix=prefix
            )
            self.assertTrue(record["passed"])
            self.assertTrue(record["lexical_inside_expected_package"])

            build_package = root / "genai-build" / "openvino_genai"
            build_package.mkdir(parents=True)
            (build_package / "__init__.py").write_text("", encoding="utf-8")
            build_fake = SimpleNamespace(__file__=str(build_package / "__init__.py"))
            with self.assertRaisesRegex(RuntimeError, "path rejection"):
                asr_worker.stock_genai_module_record(
                    build_fake, python_prefix=prefix
                )

    def test_asr_gate_requires_actual_execution_devices(self):
        self.assertFalse(streaming_bench.asr_stock_evidence_gate([])["passed"])
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            prefix = root / "prefix"
            package = prefix / "Lib" / "site-packages" / "openvino_genai"
            package.mkdir(parents=True)
            binary = package / "openvino_genai.dll"
            binary.write_bytes(b"binary")

            def manifest(path):
                return {
                    "path": str(path),
                    "kind": "file",
                    "file_count": 1,
                    "total_bytes": 1,
                    "manifest_sha256": "a" * 64,
                    "complete": True,
                    "files": [{
                        "path": str(path),
                        "bytes": 1,
                        "sha256": "b" * 64,
                    }],
                }

            condition = {
                "device": "NPU",
                "runtime": {
                    "sys_prefix": str(prefix),
                    "stock_genai": {
                        "passed": True,
                        "expected_package": str(package),
                    },
                    "runtime_assets": {
                        "hashes_complete": True,
                        "interpreter": manifest(Path("python.exe")),
                        "module": manifest(package),
                        "model": manifest(root / "model"),
                        "input": {"asset": manifest(root / "sample.wav")},
                        "loaded_binaries": {
                            "checked_after_pipeline_load": True,
                            "complete": True,
                            "binaries": [{
                                "path": str(binary),
                                "bytes": binary.stat().st_size,
                                "sha256": asr_worker.sha256(binary),
                            }],
                        },
                    },
                    "actual_device": {
                        "requested": "NPU",
                        "execution_confirmed": False,
                        "execution_devices": [],
                    },
                },
            }
            unverified = streaming_bench.asr_stock_evidence_gate([condition])
            self.assertFalse(unverified["passed"])
            self.assertIn(
                "ASR execution placement was not observed",
                " ".join(unverified["failures"][0]["reasons"]),
            )
            condition["runtime"]["actual_device"].update({
                "execution_confirmed": True,
                "execution_devices": ["NPU.0"],
            })
            self.assertTrue(streaming_bench.asr_stock_evidence_gate([condition])["passed"])
            condition["runtime"]["actual_device"]["execution_devices"] = ["CPU"]
            mismatch = streaming_bench.asr_stock_evidence_gate([condition])
            self.assertFalse(mismatch["passed"])
            self.assertIn(
                "ASR actual execution device mismatch",
                " ".join(mismatch["failures"][0]["reasons"]),
            )
            condition["runtime"]["actual_device"]["execution_devices"] = ["NPU.0"]
            condition["runtime"]["runtime_assets"]["loaded_binaries"]["binaries"] = []
            empty = streaming_bench.asr_stock_evidence_gate([condition])
            self.assertFalse(empty["passed"])
            self.assertIn(
                "post-load OpenVINO binary evidence is empty",
                " ".join(empty["failures"][0]["reasons"]),
            )
            condition["runtime"]["runtime_assets"]["loaded_binaries"]["binaries"] = [{
                "path": str(binary),
                "bytes": binary.stat().st_size,
                "sha256": "bad",
            }]
            malformed = streaming_bench.asr_stock_evidence_gate([condition])
            self.assertFalse(malformed["passed"])
            self.assertIn(
                "post-load OpenVINO binary evidence is malformed",
                " ".join(malformed["failures"][0]["reasons"]),
            )
            condition["runtime"]["runtime_assets"]["loaded_binaries"]["binaries"] = [{
                "bytes": binary.stat().st_size,
                "sha256": asr_worker.sha256(binary),
            }]
            missing_path = streaming_bench.asr_stock_evidence_gate([condition])
            self.assertFalse(missing_path["passed"])
            self.assertIn(
                "post-load OpenVINO binary has no path",
                " ".join(missing_path["failures"][0]["reasons"]),
            )
            condition["runtime"]["runtime_assets"]["loaded_binaries"]["binaries"] = [{
                "path": str(binary),
                "bytes": binary.stat().st_size,
                "sha256": "d" * 64,
            }]
            forged_hash = streaming_bench.asr_stock_evidence_gate([condition])
            self.assertFalse(forged_hash["passed"])
            self.assertIn(
                "loaded binary SHA-256 mismatch",
                " ".join(forged_hash["failures"][0]["reasons"]),
            )

    def test_runtime_asset_manifest_hashes_every_model_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            model = Path(temporary) / "model"
            model.mkdir()
            (model / "a.xml").write_text("graph", encoding="utf-8")
            (model / "b.bin").write_bytes(b"weights")
            manifest = asr_worker.asset_manifest(model)
            self.assertEqual(manifest["file_count"], 2)
            self.assertEqual(len(manifest["manifest_sha256"]), 64)
            self.assertTrue(
                all(len(item["sha256"]) == 64 for item in manifest["files"])
            )

    def test_loaded_runtime_binary_filter_excludes_mapped_model_assets(self):
        self.assertTrue(asr_worker.is_loaded_runtime_binary(
            Path("openvino_genai.dll")))
        self.assertTrue(asr_worker.is_loaded_runtime_binary(
            Path("openvino_tokenizers.pyd")))
        self.assertFalse(asr_worker.is_loaded_runtime_binary(
            Path("models/openvino_tokenizer.bin")))
        self.assertFalse(asr_worker.is_loaded_runtime_binary(
            Path("models/openvino_detokenizer.bin")))
        self.assertTrue(asr_worker.is_loaded_runtime_binary(
            Path("site-packages/openvino/libs/tbb12.dll")))
        self.assertTrue(asr_worker.is_loaded_runtime_binary(
            Path("site-packages/openvino/frontend/tensorflow/py_tensorflow_frontend.pyd")))
        self.assertFalse(asr_worker.is_loaded_runtime_binary(
            Path("C:/envs/openvino-pre/Lib/site-packages/scipy/_lib/messagestream.pyd")))
        self.assertFalse(asr_worker.is_loaded_runtime_binary(
            Path("C:/envs/openvino-pre/python312.dll")))

    def test_asset_manifest_fails_closed_on_a_file_hash_error(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            asset = root / "asset.bin"
            asset.write_bytes(b"data")
            with mock.patch.object(asr_worker, "sha256", side_effect=OSError("denied")):
                manifest = asr_worker.asset_manifest(asset)
            self.assertFalse(manifest["complete"])
            self.assertTrue(manifest["files"][0].get("error"))


class FakeAsrPipeline:
    def __init__(self, text):
        self.text = text
        self.calls = 0

    def generate(self, audio, *, language, max_new_tokens):
        self.calls += 1
        return self.text


class AsrMeasurementTests(unittest.TestCase):
    def test_serve_stops_an_active_session_and_accepts_another(self):
        commands = queue.Queue()
        events = queue.Queue()

        class CommandInput:
            def __iter__(self):
                return self

            def __next__(self):
                item = commands.get(timeout=4)
                if item is None:
                    raise StopIteration
                return item

        class SlowPipeline:
            def generate(self, *args, **kwargs):
                time.sleep(0.02)
                return "expected"

        def emit(event, **payload):
            events.put((event, payload))

        args = SimpleNamespace(device="GPU", interval=0.0, language="Chinese",
                               max_new_tokens=128, expected_text="expected", out=None)
        report = {"sessions": []}
        with mock.patch.object(asr_worker.sys, "stdin", CommandInput()), \
             mock.patch.object(asr_worker, "emit_event", side_effect=emit):
            thread = threading.Thread(target=asr_worker.serve,
                                      args=(SlowPipeline(), [], args, report), daemon=True)
            thread.start()
            self.assertEqual(events.get(timeout=2)[0], "ready")
            for label in ("one", "two"):
                commands.put(
                    'GO {"label":"'
                    + label
                    + '","interval_seconds":0.1,"max_calls":0}'
                )
                event, data = events.get(timeout=2)
                self.assertEqual((event, data["label"]), ("session_start", label))
                commands.put("STOP")
                event, data = events.get(timeout=2)
                self.assertEqual((event, data["label"]), ("session_end", label))
            commands.put("SHUTDOWN")
            thread.join(timeout=2)
            self.assertFalse(thread.is_alive(), "serve did not exit")
        self.assertEqual(len(report["sessions"]), 2)

    def test_stop_received_before_queued_go_runs_is_not_cleared(self):
        stop_was_written = threading.Event()
        second_round_ready = threading.Event()
        shutdown_ready = threading.Event()
        real_queue_cls = queue.Queue
        events = queue.Queue()

        class CommandInput:
            def __iter__(self):
                return self

            def __next__(self):
                if not hasattr(self, "stage"):
                    self.stage = 0
                stage = self.stage
                self.stage += 1
                if stage == 0:
                    return 'GO {"label":"prequeued","interval_seconds":0.1,"max_calls":0}'
                if stage == 1:
                    stop_was_written.set()
                    return "STOP"
                if stage == 2:
                    if not second_round_ready.wait(2):
                        raise TimeoutError("second round was not released")
                    return 'GO {"label":"second","interval_seconds":0.1,"max_calls":0}'
                if stage == 3:
                    time.sleep(0.03)
                    return "STOP"
                if stage == 4:
                    if not shutdown_ready.wait(2):
                        raise TimeoutError("shutdown was not released")
                    return "SHUTDOWN"
                raise StopIteration

        class DelayFirstGoQueue:
            def __init__(self):
                self.inner = real_queue_cls()
                self.delayed = False

            def put(self, item, *args, **kwargs):
                return self.inner.put(item, *args, **kwargs)

            def get(self, *args, **kwargs):
                item = self.inner.get(*args, **kwargs)
                if (
                    not self.delayed
                    and isinstance(item, asr_worker.ServeCommand)
                    and item.operation == "GO"
                ):
                    self.delayed = True
                    if not stop_was_written.wait(2):
                        raise TimeoutError("STOP was never written")
                    time.sleep(0.05)
                return item

        class SlowPipeline:
            def generate(self, *args, **kwargs):
                time.sleep(0.03)
                return "expected"

        def emit(event, **payload):
            events.put((event, payload))

        args = SimpleNamespace(
            device="GPU",
            interval=asr_worker.ASR_INTERVAL_SECONDS,
            language="Chinese",
            max_new_tokens=128,
            expected_text="expected",
            out=None,
        )
        report = {"sessions": []}
        with mock.patch.object(asr_worker.sys, "stdin", CommandInput()), \
             mock.patch.object(asr_worker.queue, "Queue", DelayFirstGoQueue), \
             mock.patch.object(asr_worker, "emit_event", side_effect=emit):
            thread = threading.Thread(
                target=asr_worker.serve,
                args=(SlowPipeline(), [], args, report),
                daemon=True,
            )
            thread.start()
            self.assertEqual(events.get(timeout=2)[0], "ready")
            self.assertEqual(events.get(timeout=2)[0], "session_start")
            event, payload = events.get(timeout=2)
            self.assertEqual(event, "session_end")
            self.assertEqual(payload["session"]["calls"], [])

            second_round_ready.set()
            self.assertEqual(events.get(timeout=2)[0], "session_start")
            self.assertEqual(events.get(timeout=2)[0], "session_end")
            shutdown_ready.set()
            thread.join(timeout=2)
            self.assertFalse(thread.is_alive(), "serve did not exit after second round")
        self.assertEqual(len(report["sessions"]), 2)
        self.assertEqual(report["sessions"][0]["calls"], [])
        self.assertLessEqual(len(report["sessions"][1]["calls"]), 1)

    def test_fixed_interval_session_records_per_call_transcripts(self):
        pipeline = FakeAsrPipeline(asr_worker.DEFAULT_EXPECTED_TEXT)
        session = asr_worker.scheduled_session(
            pipeline,
            [0.0] * 1600,
            label="fake",
            interval_seconds=0.0,
            max_calls=2,
            language="Chinese",
            max_new_tokens=128,
            expected_text=asr_worker.DEFAULT_EXPECTED_TEXT,
            stop_event=threading.Event(),
        )
        self.assertEqual(session["status"], "ok")
        self.assertEqual(len(session["calls"]), 2)
        self.assertEqual(session["summary"]["success_count"], 2)
        self.assertTrue(session["summary"]["all_compared_transcripts_match"])
        self.assertIsNotNone(session["summary"]["seconds"]["p50"])
        self.assertTrue(all(call["start_epoch_ns"] for call in session["calls"]))

    def test_error_transcript_is_retained(self):
        pipeline = FakeAsrPipeline("[ERROR] bad waveform")
        session = asr_worker.scheduled_session(
            pipeline,
            [0.0] * 1600,
            label="fake-error",
            interval_seconds=0.0,
            max_calls=1,
            language="Chinese",
            max_new_tokens=128,
            expected_text=asr_worker.DEFAULT_EXPECTED_TEXT,
            stop_event=threading.Event(),
        )
        self.assertEqual(session["status"], "error")
        self.assertIn("[ERROR]", session["calls"][0]["error"])

    def test_epoch_overlap_is_an_intersection(self):
        overlap = streaming_bench.overlap_seconds(100, 300, 200, 400)
        self.assertEqual(overlap, 100 / 1e9)
        self.assertEqual(streaming_bench.overlap_seconds(100, 199, 200, 400), 0.0)

    def test_correct_asr_interval_union_must_cover_eighty_percent_of_tts(self):
        session = {
            "label": "coverage",
            "status": "ok",
            "interval_seconds": 0.1,
            "schedule_policy": "fixed_deadline_no_drop",
            "queue_drop_count": 0,
            "calls": [
                {
                    "status": "ok",
                    "expected_match": True,
                    "start_epoch_ns": 0,
                    "end_epoch_ns": 8,
                    "transcript": "expected",
                },
                {
                    "status": "ok",
                    "expected_match": True,
                    "start_epoch_ns": 0,
                    "end_epoch_ns": 4,
                    "transcript": "expected",
                },
                {
                    "status": "ok",
                    "expected_match": False,
                    "start_epoch_ns": 8,
                    "end_epoch_ns": 10,
                    "transcript": "wrong",
                },
            ],
        }
        annotated = streaming_bench.annotate_asr_overlap(
            session, tts_start_epoch_ns=0, tts_end_epoch_ns=10
        )
        self.assertEqual(annotated["coverage_ratio"], 0.8)
        self.assertTrue(annotated["coverage_passed"])
        self.assertEqual(len(annotated["coverage_intervals_epoch_ns"]), 1)
        self.assertEqual(annotated["calls"][2]["transcript"], "wrong")

        tiny = streaming_bench.annotate_asr_overlap(
            {
                **session,
                "calls": [
                    {
                        "status": "ok",
                        "expected_match": True,
                        "start_epoch_ns": 1,
                        "end_epoch_ns": 3,
                        "transcript": "expected",
                    }
                ],
            },
            tts_start_epoch_ns=2,
            tts_end_epoch_ns=10,
        )
        self.assertEqual(tiny["overlap_correct_call_count"], 1)
        self.assertEqual(tiny["coverage_ratio"], 0.125)
        self.assertFalse(tiny["coverage_passed"])

        run = passing_asr_run()
        run["asr"]["coverage_ratio"] = tiny["coverage_ratio"]
        run["asr"]["coverage_passed"] = tiny["coverage_passed"]
        self.assertFalse(streaming_bench.concurrent_realtime_gate([run])["passed"])


if __name__ == "__main__":
    unittest.main()
