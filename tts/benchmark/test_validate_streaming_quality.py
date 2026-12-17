"""Lightweight tests for the frozen streaming quality driver; no device inference."""
import json
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmark"))

import asr_transcribe
import streaming_tts as streaming
import validate_streaming_quality as driver


def codes(values):
    rows = np.zeros((len(values), 16), dtype=np.int64)
    rows[:, 0] = values
    return rows


def audio(rows):
    return np.repeat(rows[:, 0], driver.FRAME_SAMPLES).astype(np.float32) / 1000


class FakeTensor:
    def __init__(self, value):
        self.data = value


class FakeNativePipeline:
    def __init__(self, generated):
        self.generated = generated
        self.requested = []

    def prepare_reference(self, _audio):
        return np.zeros((1, 1, 1024), np.float32), codes([101, 102, 103])[None, :, :]

    def get_generation_config(self):
        return SimpleNamespace()

    def generate_codec_stream(self, text, speaker, config, callback, chunk_frames):
        self.requested.append((text, config.language, config.rng_seed,
                               config.max_new_tokens, chunk_frames))
        delivered = 0
        for offset in range(0, len(self.generated), chunk_frames):
            temporary = self.generated[offset:offset + chunk_frames].copy()
            keep = callback(FakeTensor(temporary))
            temporary.fill(-99)  # callback must own its snapshot
            if keep is False:
                return SimpleNamespace(stop_reason="cancelled", generated_frames=delivered)
            delivered += len(temporary)
        return SimpleNamespace(stop_reason="eos", generated_frames=delivered)


class FakeDecoder:
    def __init__(self, fail_on=None):
        self.calls = 0
        self.fail_on = fail_on

    def decode(self, prefix, target, right):
        self.calls += 1
        if self.calls == self.fail_on:
            raise RuntimeError("fake decoder failure")
        return audio(target)


class FakeFullDecoder:
    def __init__(self):
        self.inputs = []

    def decode(self, reference, generated):
        self.inputs.append((reference.copy(), generated.copy()))
        return audio(np.concatenate((reference, generated)))


def fixture_stream():
    ref, generated = codes([101, 102, 103]), codes(range(1, 9))
    calls = [
        {"prefix": ref.copy(), "target": generated[:4].copy(),
         "right_context": generated[4:6].copy()},
        {"prefix": np.concatenate((ref, generated[:4])), "target": generated[4:].copy(),
         "right_context": generated[8:].copy()},
    ]
    blocks = [audio(generated[:4]), audio(generated[4:])]
    outcome = SimpleNamespace(stop_reason="eos", status="ok", cancelled=False,
                              generated_frames=8, emitted_samples=8 * driver.FRAME_SAMPLES,
                              decoded_chunks=2, error=None)
    return ref, generated, calls, blocks, outcome, audio(np.concatenate((ref, generated)))


def quality_item(item_id, drop=0.01, control_clip=0.0, candidate_clip=0.0,
                 control_duration=1.0, candidate_duration=1.0):
    return {"id": item_id, "speaker": {"drop": drop},
            "waveforms": {
                "control": {"sanity_all_pass": True, "clipping_ratio": control_clip},
                "candidate": {"sanity_all_pass": True, "clipping_ratio": candidate_clip},
                "duration_comparison": {
                    "control_seconds": control_duration,
                    "candidate_seconds": candidate_duration,
                    "candidate_over_control": candidate_duration / control_duration,
                },
            }}


class FrozenAndTranscriptTests(unittest.TestCase):
    def test_frozen_manifest_requires_matching_pre_validation_anchor(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            asset = root / "holdout.json"
            asset.write_text('{"sentences":[]}', encoding="utf-8")
            manifest = root / "manifest.json"
            driver.write_json(manifest, {
                "kind": "frozen_streaming_validation_manifest",
                "created_utc": "2026-11-15T00:00:00Z",
                "files": {
                    str(asset.resolve()): {
                        "sha256": hashlib.sha256(asset.read_bytes()).hexdigest(),
                        "bytes": asset.stat().st_size,
                    }
                },
            })
            anchor = driver.write_frozen_manifest_anchor(
                manifest, driver.frozen_manifest_anchor_path(manifest))
            verified = driver.verify_frozen_manifest(
                manifest, expected_paths=[asset],
                expected_sha256=anchor["sha256"])
            self.assertEqual(verified["sha256"], anchor["sha256"])
            self.assertEqual(verified["files"], 1)

            manifest.write_text(manifest.read_text(encoding="utf-8") + "\n",
                                encoding="utf-8")
            with self.assertRaisesRegex(driver.ValidationError, "SHA-256 frozen in the validator"):
                driver.verify_frozen_manifest(
                    manifest, expected_paths=[asset], expected_sha256=anchor["sha256"])

    def test_actual_frozen_holdout_and_legacy_english_language(self):
        frozen, meta = driver.load_frozen()
        self.assertEqual(len(frozen), 8)
        self.assertEqual({x["language"] for x in frozen}, {"Chinese", "English"})
        english = next(x for x in frozen if x["id"] == "en01")
        self.assertEqual(english["language"], "English")
        self.assertEqual(english["legacy_asr_language"], "Chinese")
        self.assertEqual(len(english["control_wav_sha256"]), 64)
        self.assertEqual(meta["asr_device"], "GPU")

    def test_chinese_and_english_normalization_and_edits(self):
        same = driver.compare_transcripts("你好，世界！", "你好 世界", "你好，世界")
        self.assertEqual(same["candidate_vs_text"]["cer"], 0)
        missing = driver.compare_transcripts("这是测试", "这是测试", "这是试")
        self.assertTrue(missing["new_deletions"])
        repeat = driver.compare_transcripts(
            "The last train leaves.", "the last train leaves", "The last train train leaves.")
        self.assertTrue(repeat["new_insertions"])
        inherited = driver.compare_transcripts("这是测试", "这是试", "这是试")
        self.assertEqual(inherited["new_deletions"], [])

    def test_empty_asr_transcript_is_scored_instead_of_losing_evidence(self):
        candidate_empty = driver.compare_transcripts("你好世界", "你好世界", "")
        self.assertEqual(candidate_empty["candidate_vs_text"]["cer"], 1.0)
        self.assertEqual(len(candidate_empty["new_deletions"]), 4)
        control_empty = driver.compare_transcripts("Hello", "", "Hello")
        self.assertEqual(control_empty["control_vs_text"]["cer"], 1.0)
        self.assertIsNone(control_empty["candidate_vs_control"])

    def test_actual_asr_wav_list_parser_receives_per_pair_language(self):
        pairs = [{"id": "z", "language": "Chinese", "control_wav": "z-g.wav", "candidate_wav": "z-c.wav"},
                 {"id": "e", "language": "English", "control_wav": "e-g.wav", "candidate_wav": "e-c.wav"}]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "asr-inputs.json"
            driver.write_json(path, driver.make_asr_inputs(pairs))
            parsed = asr_transcribe.load_wav_items(str(path), "Chinese")
            self.assertEqual([item["language"] for item in parsed],
                             ["Chinese", "Chinese", "English", "English"])

    def test_quality_uses_both_cers_against_frozen_text_and_checks_voice(self):
        pairs = [{"id": "z", "text": "你好世界", "language": "Chinese"},
                 {"id": "e", "text": "Hello world", "language": "English"}]
        paired = [{"id": "z", "control_text": "你好世界", "candidate_text": "你好世界"},
                  {"id": "e", "control_text": "hello world", "candidate_text": "hello world"}]
        quality = {"pairs": [quality_item("z"), quality_item("e")]}
        report = driver.validate_quality(pairs, paired, quality, {"z", "e"})
        self.assertTrue(report["overall_cer"]["pass"])
        self.assertEqual(report["overall_cer"]["reference_characters"], 14)
        self.assertEqual(report["direct_candidate_vs_control_cer"]["cer"], 0.0)
        self.assertEqual(report["pairs"][0]["duration_comparison"]["candidate_over_control"], 1.0)
        self.assertEqual(report["failures"], [])
        quality["pairs"][1] = quality_item("e", drop=0.051, candidate_clip=0.01)
        report = driver.validate_quality(pairs, paired, quality, {"z", "e"})
        self.assertTrue(any("voice cosine" in s for s in report["failures"]))
        self.assertTrue(any("clipping" in s for s in report["failures"]))

    def test_quality_rejects_incomplete_or_worse_transcripts(self):
        pairs = [{"id": "z", "text": "你好世界", "language": "Chinese"}]
        paired = [{"id": "z", "control_text": "你好世界", "candidate_text": "你好世"}]
        quality = {"pairs": [quality_item("z")]}
        report = driver.validate_quality(pairs, paired, quality, {"z", "e"})
        self.assertFalse(report["overall_cer"]["pass"])
        self.assertTrue(any("new deletion" in s for s in report["failures"]))
        self.assertTrue(any("entire frozen set" in s for s in report["failures"]))

    def test_quality_compares_both_cers_to_the_input_text(self):
        pairs = [{"id": "z", "text": "你好世界", "language": "Chinese"}]
        paired = [{"id": "z", "control_text": "你好世", "candidate_text": "你好世界"}]
        report = driver.validate_quality(pairs, paired, {"pairs": [quality_item("z")]}, {"z"})
        self.assertEqual(report["overall_cer"]["control_edits"], 1)
        self.assertEqual(report["overall_cer"]["candidate_edits"], 0)
        self.assertEqual(report["direct_candidate_vs_control_cer"]["edit_distance"], 1)
        self.assertEqual(report["direct_candidate_vs_control_cer"]["reference_characters"], 3)
        self.assertTrue(report["overall_cer"]["pass"])

    def test_quality_requires_a_reviewable_duration_comparison(self):
        pairs = [{"id": "z", "text": "你好世界", "language": "Chinese"}]
        paired = [{"id": "z", "control_text": "你好世界", "candidate_text": "你好世界"}]
        item = quality_item("z")
        del item["waveforms"]["duration_comparison"]
        report = driver.validate_quality(pairs, paired, {"pairs": [item]}, {"z"})
        self.assertTrue(any("duration comparison" in reason for reason in report["failures"]))
        item = quality_item("z")
        item["waveforms"]["duration_comparison"]["candidate_over_control"] = 0.5
        report = driver.validate_quality(pairs, paired, {"pairs": [item]}, {"z"})
        self.assertTrue(any("duration comparison" in reason for reason in report["failures"]))

    def test_direct_cer_is_marked_incomplete_for_empty_control_transcript(self):
        pairs = [{"id": "z", "text": "你好世界", "language": "Chinese"}]
        paired = [{"id": "z", "control_text": "", "candidate_text": "你好世界"}]
        report = driver.validate_quality(pairs, paired, {"pairs": [quality_item("z")]}, {"z"})
        direct = report["direct_candidate_vs_control_cer"]
        self.assertFalse(direct["complete"])
        self.assertIsNone(direct["cer"])

    def test_candidate_constructor_keeps_native_four_and_pcm_eight(self):
        specs = driver.read_json(ROOT / "runs" / "tts-stream-20261115" / "assessment" / "candidates.json")
        spec = driver.bench.normalize_spec("H1P4", specs["H1P4"])

        class Constructor:
            def __init__(self, model_dir, device, decoder_device, native_chunk_frames,
                         chunk_frames, pipeline_properties, local_genai):
                self.native_chunk_frames = native_chunk_frames
                self.chunk_frames = chunk_frames
                self.decoder_device = decoder_device
                self.properties = pipeline_properties

        with tempfile.TemporaryDirectory() as temp:
            instance, _ = driver.bench.construct_streaming_tts(
                Constructor, spec, chunk_frames=8, cache_dir=Path(temp))
        self.assertEqual((instance.native_chunk_frames, instance.chunk_frames), (4, 8))
        self.assertEqual(instance.decoder_device, "GPU")

    def test_ambient_predictor_switch_cannot_leak_into_another_candidate(self):
        with mock.patch.dict(driver.os.environ, {
                "OV_GENAI_QWEN_TTS_PREDICTOR_PREFILL2": "1",
                "OV_GENAI_QWEN_TTS_UNLISTED_EXPERIMENT": "1"}, clear=False):
            effective = driver.apply_candidate_env({"env": {
                "OV_GENAI_QWEN_TTS_PREDICTOR_PREFILL2": "0",
                "TEST_CANDIDATE_SETTING": "value"}})
            self.assertEqual(driver.os.environ["OV_GENAI_QWEN_TTS_PREDICTOR_PREFILL2"], "0")
            self.assertNotIn("OV_GENAI_QWEN_TTS_UNLISTED_EXPERIMENT", driver.os.environ)
            self.assertEqual(effective["OV_GENAI_QWEN_TTS_PREDICTOR_PREFILL2"], "0")
            self.assertNotIn("OV_GENAI_QWEN_TTS_UNLISTED_EXPERIMENT", effective)


class StreamEvidenceTests(unittest.TestCase):
    def test_exact_frames_reference_trim_and_explicit_seam_threshold(self):
        ref, gen, calls, blocks, outcome, full = fixture_stream()
        result = driver.stream_checks(ref, gen, calls, blocks, outcome, full, 96, 2, 0.0)
        self.assertEqual(result["failures"], [])
        self.assertEqual(result["pending_review"], [])
        self.assertEqual(result["reference_trim_samples"], 3 * driver.FRAME_SAMPLES)
        self.assertEqual(result["stream_samples"], 8 * driver.FRAME_SAMPLES)
        self.assertEqual(result["rms_difference_vs_same_codec_full_decode"], 0.0)
        self.assertEqual(result["seams"][0]["sample"], 4 * driver.FRAME_SAMPLES)
        review = driver.stream_checks(ref, gen, calls, blocks, outcome, full, 96, 2, None)
        self.assertTrue(review["pending_review"])

    def test_rejects_bad_reference_reordered_target_and_wrong_count(self):
        ref, gen, calls, blocks, outcome, full = fixture_stream()
        calls[0]["prefix"][0, 0] = -1
        calls[1]["target"] = calls[1]["target"][::-1].copy()
        outcome.emitted_samples -= 1
        result = driver.stream_checks(ref, gen, calls, blocks, outcome, full, 96, 2, 0.1)
        self.assertTrue(any("prefix differs" in s for s in result["failures"]))
        self.assertTrue(any("reordered" in s for s in result["failures"]))
        self.assertTrue(any("sample count" in s for s in result["failures"]))

    def test_seam_excess_compares_same_frame_full_decode(self):
        ref, gen, calls, blocks, outcome, full = fixture_stream()
        blocks[1][0] += 0.5
        result = driver.stream_checks(ref, gen, calls, blocks, outcome, full, 96, 2, 0.1)
        self.assertGreater(result["seams"][0]["jump_excess"], 0.1)
        self.assertTrue(any("seam jump" in s for s in result["failures"]))

    def test_full_decoder_uses_real_openvino_api_on_a_tiny_cpu_graph(self):
        import openvino as ov
        from openvino import opset13 as ops

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            parameter = ops.parameter([1, 16, -1], np.int64, name="audio_codes")
            output = ops.convert(parameter, ov.Type.f32)
            output.output(0).get_tensor().set_names({"waveform"})
            model = ov.Model([output], [parameter])
            ov.save_model(model, root / "openvino_codec_decoder.xml")
            decoder = driver.FullDecoder(root, root / "cpu-cache")
            ref, generated = codes([101, 102]), codes([1, 2, 3])
            actual = decoder.decode(ref, generated)
            expected = np.concatenate((ref, generated), axis=0).T[None].astype(np.float32).reshape(-1)
            np.testing.assert_array_equal(actual, expected)

    def test_non_eos_and_error_details_are_saved_but_never_accepted(self):
        for reason in ("error", "cancelled", "max_new_tokens"):
            with self.subTest(reason=reason), tempfile.TemporaryDirectory() as temp:
                capture = driver.Capture(lambda value: value)
                ref, generated = codes([101, 102]), codes([1, 2, 3, 4])

                class Partial:
                    left_context_frames = 96
                    right_context_frames = 2
                    def prepare_voice(self):
                        return SimpleNamespace(ref_codec_ids=ref)
                    def generate_stream(self, text, on_pcm, **kwargs):
                        capture.code_batches.append(generated.copy())
                        on_pcm(audio(generated))
                        status = "error" if reason == "error" else "cancelled" if reason == "cancelled" else "ok"
                        return SimpleNamespace(stop_reason=reason, status=status, cancelled=reason == "cancelled",
                                               generated_frames=4, emitted_samples=4 * driver.FRAME_SAMPLES,
                                               decoded_chunks=1, error="decode failed" if reason == "error" else None,
                                               error_stage="decode" if reason == "error" else None)

                full_decoder = mock.Mock()
                record = driver.run_sentence(Partial(), capture, lambda x: x,
                                             {"id": "en01", "text": "Hello", "language": "English"},
                                             full_decoder, Path(temp), None)
                self.assertEqual(record["status"], "failed")
                self.assertTrue(any("only clean eos" in s for s in record["failures"]))
                self.assertEqual(record["outcome"]["stop_reason"], reason)
                full_decoder.decode.assert_not_called()
                self.assertTrue(Path(record["candidate_wav"]).is_file())
                with np.load(record["codec_evidence"]) as evidence:
                    np.testing.assert_array_equal(evidence["generated_codes"], generated)
                if reason == "error":
                    self.assertEqual(record["outcome"]["error"], "decode failed")

    def test_error_status_is_rejected_even_if_stop_reason_says_eos(self):
        capture = driver.Capture(lambda value: value)
        ref, generated = codes([101, 102]), codes([1, 2])

        class InconsistentRuntime:
            left_context_frames = 96
            right_context_frames = 2
            def prepare_voice(self):
                return SimpleNamespace(ref_codec_ids=ref)
            def generate_stream(self, text, on_pcm, **kwargs):
                capture.code_batches.append(generated.copy())
                on_pcm(audio(generated))
                return SimpleNamespace(stop_reason="eos", status="error", cancelled=False,
                                       generated_frames=2, emitted_samples=2 * driver.FRAME_SAMPLES,
                                       decoded_chunks=1, error="decoder failed", error_stage="decode")

        full_decoder = mock.Mock()
        with tempfile.TemporaryDirectory() as temp:
            record = driver.run_sentence(InconsistentRuntime(), capture, lambda value: value,
                                         {"id": "q03", "text": "测试", "language": "Chinese"},
                                         full_decoder, Path(temp), None)
        self.assertEqual(record["status"], "failed")
        self.assertFalse(record["eligible_for_asr"])
        self.assertTrue(any("only clean eos" in reason for reason in record["failures"]))
        full_decoder.decode.assert_not_called()

    def test_missing_status_is_not_treated_as_an_implicit_success(self):
        capture = driver.Capture(lambda value: value)
        ref, generated = codes([101, 102]), codes([1, 2])

        class MissingStatus:
            left_context_frames = 96
            right_context_frames = 2
            def prepare_voice(self):
                return SimpleNamespace(ref_codec_ids=ref)
            def generate_stream(self, text, on_pcm, **kwargs):
                capture.code_batches.append(generated.copy())
                on_pcm(audio(generated))
                return SimpleNamespace(stop_reason="eos", cancelled=False,
                                       generated_frames=2, emitted_samples=2 * driver.FRAME_SAMPLES,
                                       decoded_chunks=1)

        full_decoder = mock.Mock()
        with tempfile.TemporaryDirectory() as temp:
            record = driver.run_sentence(MissingStatus(), capture, lambda value: value,
                                         {"id": "q03", "text": "测试", "language": "Chinese"},
                                         full_decoder, Path(temp), None)
        self.assertEqual(record["status"], "failed")
        self.assertFalse(record["eligible_for_asr"])
        full_decoder.decode.assert_not_called()

    def test_real_streaming_wrapper_with_fake_native_and_decoder(self):
        streaming.clear_voice_cache()
        pipeline = FakeNativePipeline(codes(range(1, 11)))
        decoder = FakeDecoder()
        full_decoder = FakeFullDecoder()
        with tempfile.TemporaryDirectory() as temp, \
             mock.patch.object(streaming.StreamingTTS, "_model_fingerprint", return_value="unit"), \
             mock.patch.object(streaming.StreamingTTS, "_voice_cache_key", return_value="quality-unit"), \
             mock.patch.object(streaming.StreamingTTS, "_load_reference_tensor", return_value=object()):
            tts = streaming.StreamingTTS(
                device="CPU", native_chunk_frames=4, chunk_frames=4,
                left_context_frames=96, right_context_frames=2,
                cache_dir=Path(temp) / "pipeline", decoder_cache_dir=Path(temp) / "decoder",
                local_genai=False, pipeline_factory=lambda owner: pipeline,
                decoder_factory=lambda owner: decoder)
            capture = driver.install_capture(tts, streaming._as_codes)
            record = driver.run_sentence(tts, capture, streaming._codes_array,
                                         {"id": "en01", "text": "Hello there.", "language": "English"},
                                         full_decoder, Path(temp), 0.0)
            self.assertEqual(record["status"], "ok", record)
            self.assertEqual(pipeline.requested, [("Hello there.", "English", 1234, 256, 4)])
            self.assertEqual(record["stream_checks"]["reference_frames"], 3)
            self.assertEqual(record["stream_checks"]["generated_frames"], 10)
            self.assertEqual(record["stream_checks"]["chunk_samples"],
                             [4 * driver.FRAME_SAMPLES, 4 * driver.FRAME_SAMPLES, 2 * driver.FRAME_SAMPLES])
            np.testing.assert_array_equal(full_decoder.inputs[0][1], codes(range(1, 11)))
            with np.load(record["codec_evidence"]) as evidence:
                np.testing.assert_array_equal(evidence["generated_codes"], codes(range(1, 11)))
                self.assertEqual(len(evidence["full_decode_raw_pcm"]), 13 * driver.FRAME_SAMPLES)

    def test_seam_failure_is_transcribable_but_remains_failed(self):
        class AudibleSeam(FakeDecoder):
            def decode(self, prefix, target, right):
                pcm = super().decode(prefix, target, right)
                if self.calls == 2:
                    pcm[0] += 0.5
                return pcm

        streaming.clear_voice_cache()
        pipeline, decoder = FakeNativePipeline(codes(range(1, 11))), AudibleSeam()
        with tempfile.TemporaryDirectory() as temp, \
             mock.patch.object(streaming.StreamingTTS, "_model_fingerprint", return_value="unit"), \
             mock.patch.object(streaming.StreamingTTS, "_voice_cache_key", return_value="quality-seam"), \
             mock.patch.object(streaming.StreamingTTS, "_load_reference_tensor", return_value=object()):
            tts = streaming.StreamingTTS(
                device="CPU", native_chunk_frames=4, chunk_frames=4,
                cache_dir=Path(temp) / "pipeline", decoder_cache_dir=Path(temp) / "decoder",
                local_genai=False, pipeline_factory=lambda owner: pipeline,
                decoder_factory=lambda owner: decoder)
            capture = driver.install_capture(tts, streaming._as_codes)
            record = driver.run_sentence(tts, capture, streaming._codes_array,
                                         {"id": "q03", "text": "测试", "language": "Chinese"},
                                         FakeFullDecoder(), Path(temp), 0.1)
            self.assertEqual(record["status"], "failed")
            self.assertTrue(record["eligible_for_asr"])
            self.assertTrue(any("seam jump" in reason for reason in record["failures"]))

    def test_actual_streaming_runtime_failure_preserves_error_details(self):
        streaming.clear_voice_cache()
        pipeline = FakeNativePipeline(codes(range(1, 11)))
        decoder = FakeDecoder(fail_on=2)
        with tempfile.TemporaryDirectory() as temp, \
             mock.patch.object(streaming.StreamingTTS, "_model_fingerprint", return_value="unit"), \
             mock.patch.object(streaming.StreamingTTS, "_voice_cache_key", return_value="quality-error"), \
             mock.patch.object(streaming.StreamingTTS, "_load_reference_tensor", return_value=object()):
            tts = streaming.StreamingTTS(
                device="CPU", native_chunk_frames=4, chunk_frames=4,
                cache_dir=Path(temp) / "pipeline", decoder_cache_dir=Path(temp) / "decoder",
                local_genai=False, pipeline_factory=lambda owner: pipeline,
                decoder_factory=lambda owner: decoder)
            capture = driver.install_capture(tts, streaming._as_codes)
            full_decoder = mock.Mock()
            record = driver.run_sentence(tts, capture, streaming._codes_array,
                                         {"id": "q03", "text": "测试", "language": "Chinese"},
                                         full_decoder, Path(temp), None)
            self.assertEqual(record["status"], "failed")
            self.assertEqual(record["outcome"]["stop_reason"], "error")
            self.assertEqual(record["outcome"]["error_stage"], "decode")
            self.assertIn("fake decoder failure", record["outcome"]["error"])
            self.assertGreater(record["captured_samples"], 0)
            full_decoder.decode.assert_not_called()
            self.assertTrue(Path(record["codec_evidence"]).exists())

    def test_evidence_write_failures_are_preserved_and_never_eligible(self):
        capture = driver.Capture(lambda value: value)
        ref, generated = codes([101, 102]), codes(range(1, 6))

        class Complete:
            left_context_frames = 96
            right_context_frames = 2
            def prepare_voice(self):
                return SimpleNamespace(ref_codec_ids=ref)
            def generate_stream(self, text, on_pcm, **kwargs):
                capture.code_batches.append(generated.copy())
                on_pcm(audio(generated))
                return SimpleNamespace(stop_reason="eos", status="ok", cancelled=False,
                                       generated_frames=5, emitted_samples=5 * driver.FRAME_SAMPLES,
                                       decoded_chunks=1)

        with tempfile.TemporaryDirectory() as temp, \
             mock.patch.object(driver, "save_evidence", side_effect=OSError("npz denied")), \
             mock.patch.object(driver.sf, "write", side_effect=OSError("wav denied")):
            record = driver.run_sentence(Complete(), capture, lambda value: value,
                                         {"id": "q03", "text": "测试", "language": "Chinese"},
                                         FakeFullDecoder(), Path(temp), 0.0)
        self.assertEqual(record["status"], "failed")
        self.assertFalse(record["eligible_for_asr"])
        self.assertEqual(len(record["evidence_errors"]), 3)
        self.assertTrue(any("codec NPZ evidence save failed" in reason for reason in record["failures"]))
        self.assertEqual(sum("candidate WAV evidence save failed" in reason
                             for reason in record["failures"]), 1)
        self.assertEqual(sum("same-codec full WAV evidence save failed" in reason
                             for reason in record["failures"]), 1)


class CliTests(unittest.TestCase):
    def test_existing_output_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            package = root / "runtime" / "openvino_genai"
            package.mkdir(parents=True)
            (package / "__init__.py").write_text("", encoding="utf-8")
            output = root / "output"
            output.mkdir()
            existing = output / "keep.txt"
            existing.write_text("untouched", encoding="utf-8")
            argv = ["--candidate", "H1", "--candidates-file", str(root / "candidates.json"),
                    "--chunk-frames", "8", "--runtime-root", str(package.parent),
                    "--cache-dir", str(root / "cache"), "--out-dir", str(output)]
            with self.assertRaises(SystemExit) as exc, mock.patch("sys.stderr"):
                driver.main(argv)
            self.assertEqual(exc.exception.code, 2)
            self.assertEqual(existing.read_text(encoding="utf-8"), "untouched")

    def test_review_and_failed_results_have_distinct_exit_codes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            package = root / "runtime" / "openvino_genai"
            package.mkdir(parents=True)
            (package / "__init__.py").write_text("", encoding="utf-8")
            base = ["--candidate", "H1", "--candidates-file", str(root / "candidates.json"),
                    "--chunk-frames", "8", "--runtime-root", str(package.parent),
                    "--cache-dir", str(root / "cache")]
            def review(_args, _out, report):
                report["pending_review"].append("listen to seam")
            with mock.patch.object(driver, "run", side_effect=review):
                self.assertEqual(driver.main(base + ["--out-dir", str(root / "review")]), 2)
            self.assertEqual(driver.read_json(root / "review" / "acceptance.json")["status"], "review_required")
            def fail(_args, _out, report):
                report["failures"].append("stop_reason=error")
            with mock.patch.object(driver, "run", side_effect=fail):
                self.assertEqual(driver.main(base + ["--out-dir", str(root / "failed")]), 1)
            self.assertEqual(driver.read_json(root / "failed" / "acceptance.json")["status"], "failed")

    def test_driver_orchestrates_bilingual_controls_and_preserves_seam_failure(self):
        frozen_all, baseline = driver.load_frozen()
        frozen = [frozen_all[0], next(item for item in frozen_all if item["id"] == "en01")]
        ref_meta = driver.read_json(ROOT / "assets" / "reference.json")
        text_by_control = {str(Path(item["control_wav"]).resolve()): item["text"] for item in frozen}
        seen = {}
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            package = root / "runtime" / "openvino_genai"
            package.mkdir(parents=True)
            (package / "__init__.py").write_text("", encoding="utf-8")
            candidates = root / "candidates.json"
            driver.write_json(candidates, {"T": {"device": "CPU", "devices": {"codec_decoder": "CPU"},
                                                   "env": {"OV_GENAI_QWEN_TTS_PREDICTOR_PREFILL2": "1"},
                                                   "constructor_kwargs": {"native_chunk_frames": 4}}})
            out = root / "out"
            out.mkdir()
            fake_pipeline = SimpleNamespace(generate_codec_stream=lambda *args: None)
            fake_tts = SimpleNamespace(
                _pipe=fake_pipeline, _ensure_decoder=lambda *args: None, chunk_frames=8,
                model_dir=Path(baseline["speaker_model_dir"]),
                reference_audio=ROOT / ref_meta["audio"], reference_text=ref_meta["text"])
            fake_genai = SimpleNamespace(__file__=str(package / "__init__.py"),
                                         Text2SpeechPipeline=type("Pipe", (), {"generate_codec_stream": lambda *a: None}))
            fake_streaming = SimpleNamespace(__file__=str(ROOT / "streaming_tts.py"), StreamingTTS=object,
                                             _as_codes=lambda x: x, _codes_array=lambda x: x)

            def fake_import(name):
                return {"openvino_genai": fake_genai, "streaming_tts": fake_streaming}[name]

            def construct(_cls, spec, **kwargs):
                seen["spec"] = spec
                return fake_tts, {"kwargs": {"native_chunk_frames": 4, "chunk_frames": 8}}

            def sentence(_tts, _capture, _codes, item, _full, output, _limit):
                wav = output / f"stream_{item['id']}.wav"
                wav.write_bytes(b"test evidence")
                text_by_control[str(wav.resolve())] = item["text"]
                seam_failed = item["id"] == frozen[0]["id"]
                return {"id": item["id"], "status": "failed" if seam_failed else "ok",
                        "eligible_for_asr": True, "candidate_wav": str(wav.resolve()),
                        "candidate_wav_sha256": driver.sha256(wav),
                        "captured_codec_frames": 1,
                        "failures": ["seam jump excess exceeds configured limit"] if seam_failed else [],
                        "pending_review": []}

            def child(command, output, label):
                seen[label] = command
                target = Path(command[command.index("--out") + 1])
                if label == "asr":
                    inputs = driver.read_json(Path(command[command.index("--wavs") + 1]))
                    seen["asr_inputs"] = inputs
                    driver.write_json(target, {"device": "GPU", "model_dir": baseline["asr_model_dir"],
                                               "genai_version": baseline["legacy_asr_genai_version"],
                                               "results": [{**item, "transcript": text_by_control[item["path"]]}
                                                           for item in inputs]})
                else:
                    pairs = driver.read_json(Path(command[command.index("--pairs") + 1]))
                    driver.write_json(target, {"pairs": [quality_item(item["id"]) for item in pairs]})
                return {"command": command, "returncode": 0}

            args = driver.build_parser().parse_args([
                "--candidate", "T", "--candidates-file", str(candidates), "--chunk-frames", "8",
                "--runtime-root", str(package.parent), "--cache-dir", str(root / "cache"),
                "--out-dir", str(out), "--seam-max-excess", "0.1"])
            report = {"failures": [], "pending_review": []}
            with mock.patch.dict(sys.modules), mock.patch.dict(driver.os.environ), \
                 mock.patch.object(driver, "load_frozen", return_value=(frozen, baseline)), \
                 mock.patch.object(driver, "verify_frozen_manifest", return_value={"files": 1}), \
                 mock.patch.object(driver.sov, "setup_local_genai"), \
                 mock.patch.object(driver.importlib, "import_module", side_effect=fake_import), \
                 mock.patch.object(driver.bench, "construct_streaming_tts", side_effect=construct), \
                 mock.patch.object(driver, "FullDecoder"), \
                 mock.patch.object(driver, "run_sentence", side_effect=sentence), \
                 mock.patch.object(driver, "run_child", side_effect=child):
                sys.modules.pop("openvino_genai", None)
                driver.run(args, out, report)
            self.assertEqual([item["language"] for item in seen["asr_inputs"]],
                             ["Chinese", "Chinese", "English", "English"])
            self.assertEqual(seen["spec"]["env"]["OV_GENAI_QWEN_TTS_PREDICTOR_PREFILL2"], "1")
            self.assertEqual(seen["spec"]["constructor_kwargs"]["native_chunk_frames"], 4)
            self.assertIn("--device", seen["asr"])
            self.assertTrue(any("seam jump" in reason for reason in report["failures"]))
            compared = driver.read_json(out / "quality_comparison.json")
            self.assertEqual({item["id"] for item in compared["pairs"]}, {item["id"] for item in frozen})


if __name__ == "__main__":
    unittest.main()
