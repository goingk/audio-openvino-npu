import dataclasses
import os
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import openvino as ov

import streaming_tts
from streaming_tts import (
    CODEC_FRAME_SAMPLES,
    GenAIBackendError,
    NativeStreamingUnavailable,
    StreamingSessionBusy,
    StreamingTTS,
    _file_change_signature,
    _own_array,
    clear_voice_cache,
)


class FakeConfig:
    def __init__(self):
        self.language = "Chinese"
        self.rng_seed = 0
        self.max_new_tokens = 100
        self.ref_text = ""
        self.ref_codec_ids = None


class FakeResult:
    def __init__(self, frames, cancelled, stop_reason=None):
        self.generated_frames = frames
        self.stop_reason = stop_reason or ("cancelled" if cancelled else "eos")


class FakePipeline:
    def __init__(self, generated_frames, native_chunk, marker=0):
        self.generated_frames = generated_frames
        self.native_chunk = native_chunk
        self.marker = marker
        self.prepare_calls = 0
        self.native_calls = 0
        self.prepare_audio = None
        self.prepare_hook = None
        self.native_exception = None
        self.native_stop_reason = None
        self.ref_codes = self._reference_codes(65, marker)
        self.speaker = ov.Tensor(np.full((8,), marker, dtype=np.float32))
        self.last_config = None
        self.last_speaker = None

    @staticmethod
    def _reference_codes(count, marker):
        rows = np.empty((count, 16), dtype=np.int64)
        rows[:, 0] = np.arange(1000 + marker * 100, 1000 + marker * 100 + count)
        rows[:, 1:] = 7 + marker
        return rows

    def prepare_reference(self, audio):
        self.prepare_calls += 1
        self.prepare_audio = audio
        if self.prepare_hook is not None:
            self.prepare_hook(self)
        return ov.Tensor(self.speaker.data), ov.Tensor(self.ref_codes[None, :, :])

    def get_generation_config(self):
        return FakeConfig()

    def generate_codec_stream(self, text, speaker, config, callback, chunk_frames):
        self.native_calls += 1
        self.last_config = config
        self.last_speaker = speaker
        self.assert_native_contract(speaker, config, chunk_frames)
        if self.native_exception is not None:
            raise self.native_exception
        rows = np.empty((self.generated_frames, 16), dtype=np.int64)
        rows[:, 0] = np.arange(1, self.generated_frames + 1)
        rows[:, 1:] = 11
        accepted = 0
        cancelled = False
        for start in range(0, len(rows), chunk_frames):
            batch = rows[start : start + chunk_frames]
            if callback(ov.Tensor(batch)) is False:
                cancelled = True
                break
            accepted += len(batch)
        return FakeResult(accepted, cancelled, self.native_stop_reason)

    def assert_native_contract(self, speaker, config, chunk_frames):
        if chunk_frames not in (2, 4, 8):
            raise AssertionError(chunk_frames)
        if config.ref_codec_ids is None:
            raise AssertionError("missing ref_codec_ids")


class RecordingDecoder:
    def __init__(self, nonfinite=False, fail_at_call=None):
        self.calls = []
        self.nonfinite = nonfinite
        self.nonfinite_emitted = False
        self.fail_at_call = fail_at_call

    def decode(self, prefix, target, right):
        if self.fail_at_call is not None and len(self.calls) == self.fail_at_call:
            self.calls.append((prefix.copy(), target.copy(), right.copy()))
            raise RuntimeError("decoder failed")
        self.calls.append((prefix.copy(), target.copy(), right.copy()))
        pcm = np.repeat(target[:, 0], CODEC_FRAME_SAMPLES).astype(np.float32)
        if self.nonfinite and not self.nonfinite_emitted:
            pcm[0] = np.nan
            self.nonfinite_emitted = True
        return pcm


class StreamingTTSTests(unittest.TestCase):
    def setUp(self):
        clear_voice_cache()
        self.cache_key = f"unit-{self._testMethodName}"
        self._temp = tempfile.TemporaryDirectory()
        self.addCleanup(self._temp.cleanup)
        self.temp_root = Path(self._temp.name)
        self.pipeline_cache = self.temp_root / "pipeline-cache"
        self.decoder_cache = self.temp_root / "decoder-cache"

    def _make(
        self,
        generated,
        native_chunk,
        chunk,
        left=96,
        right=2,
        nonfinite=False,
        fail_decode=False,
        queue_maxsize=32,
        prepare=True,
    ):
        pipeline = FakePipeline(generated, native_chunk)
        decoder = RecordingDecoder(
            nonfinite=nonfinite, fail_at_call=0 if fail_decode else None
        )
        with (
            mock.patch.object(StreamingTTS, "_voice_cache_key", return_value=self.cache_key),
            mock.patch.object(StreamingTTS, "_load_reference_tensor", return_value=object()),
        ):
            engine = StreamingTTS(
                device="CPU",
                decoder_device="CPU",
                native_chunk_frames=native_chunk,
                chunk_frames=chunk,
                left_context_frames=left,
                right_context_frames=right,
                queue_maxsize=queue_maxsize,
                cache_dir=self.pipeline_cache,
                decoder_cache_dir=self.decoder_cache,
                prepare=prepare,
                pipeline_factory=lambda owner: pipeline,
                decoder_factory=lambda owner: decoder,
            )
        engine._voice_cache_key = lambda pipeline_identity=None: self.cache_key
        return engine, pipeline, decoder

    def _create_model(self, name="model"):
        model = self.temp_root / name
        model.mkdir()
        (model / "config.json").write_text('{"model":"test"}', encoding="utf-8")
        (model / "weights.bin").write_bytes(b"A" * 4096)
        return model

    def _create_reference(self, name="reference.wav", data=b"RRRR"):
        reference = self.temp_root / name
        reference.write_bytes(data)
        return reference

    def _create_genai_package(self, parent_name):
        parent = self.temp_root / parent_name
        package = parent / "openvino_genai"
        package.mkdir(parents=True)
        (package / "__init__.py").write_text("", encoding="utf-8")
        return parent, package

    @staticmethod
    def _rewrite_preserving_metadata(path, data):
        before = path.stat()
        path.write_bytes(data)
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
        after = path.stat()
        if after.st_size != before.st_size or after.st_mtime_ns != before.st_mtime_ns:
            raise AssertionError("test rewrite did not preserve size and mtime")
        return before, after

    def test_long_stream_reference_prefix_order_and_tail(self):
        for native_chunk, chunk, left in (
            (4, 4, 96),
            (8, 8, 128),
            (4, 8, 96),
            (2, 4, 96),
            (2, 8, 96),
        ):
            with self.subTest(native_chunk=native_chunk, chunk=chunk, left=left):
                clear_voice_cache()
                self.cache_key = f"long-{native_chunk}-{chunk}-{left}"
                generated = 137
                engine, _, decoder = self._make(
                    generated, native_chunk, chunk, left=left, right=2
                )
                observed = []

                def on_pcm(pcm):
                    self.assertEqual(pcm.dtype, np.float32)
                    self.assertEqual(pcm.ndim, 1)
                    self.assertEqual(len(pcm) % CODEC_FRAME_SAMPLES, 0)
                    observed.append(pcm.copy())

                result = engine.generate_stream("测试长流", on_pcm)

                self.assertEqual(result.status, "ok")
                self.assertIsNone(result.error)
                self.assertIsNone(result.error_stage)
                self.assertEqual(result.generated_frames, generated)
                self.assertEqual(result.emitted_samples, generated * CODEC_FRAME_SAMPLES)
                self.assertEqual(result.acknowledged_samples, generated * CODEC_FRAME_SAMPLES)
                frame_ids = np.concatenate(observed)[::CODEC_FRAME_SAMPLES]
                self.assertEqual(frame_ids.tolist(), list(range(1, generated + 1)))

                block_frames = [len(pcm) // CODEC_FRAME_SAMPLES for pcm in observed]
                self.assertTrue(all(1 <= count <= chunk for count in block_frames))
                self.assertLessEqual(block_frames[-1], chunk)
                self.assertEqual(sum(block_frames), generated)

                self.assertEqual(len(decoder.calls[0][0]), 65)
                self.assertEqual(
                    decoder.calls[0][0][:, 0].tolist(),
                    list(range(1000, 1065)),
                )
                self.assertTrue(all(len(call[0]) <= left for call in decoder.calls[1:]))

                cursor = 1
                for index, (prefix, target, right) in enumerate(decoder.calls):
                    target_ids = target[:, 0]
                    self.assertEqual(target_ids.tolist(), list(range(cursor, cursor + len(target))))
                    expected_right = list(
                        range(cursor + len(target), min(generated + 1, cursor + len(target) + 2))
                    )
                    self.assertEqual(right[:, 0].tolist(), expected_right)
                    if index == 0:
                        self.assertEqual(prefix[:, 0].tolist(), list(range(1000, 1065)))
                    cursor += len(target)
                self.assertEqual(cursor, generated + 1)

    def test_right_zero_has_unique_contiguous_output(self):
        engine, _, decoder = self._make(101, 4, 4, left=96, right=0)
        output = []
        engine.generate_stream("无右上下文", lambda pcm: output.append(pcm))
        expected = list(range(1, 102))
        actual = np.concatenate(output)[::CODEC_FRAME_SAMPLES].astype(np.int64).tolist()
        self.assertEqual(actual, expected)
        self.assertTrue(all(len(call[2]) == 0 for call in decoder.calls))
        flattened = np.concatenate([call[1][:, 0] for call in decoder.calls]).tolist()
        self.assertEqual(flattened, expected)

    def test_short_tail_is_one_partial_block(self):
        engine, _, decoder = self._make(66, 4, 4, left=96, right=2)
        lengths = []
        engine.generate_stream("尾块", lambda pcm: lengths.append(len(pcm)))
        self.assertEqual(len(lengths), 17)
        self.assertTrue(all(n == 4 * CODEC_FRAME_SAMPLES for n in lengths[:-1]))
        self.assertEqual(lengths[-1], 2 * CODEC_FRAME_SAMPLES)
        self.assertEqual([len(call[1]) for call in decoder.calls][-1], 2)

    def test_prepare_reference_is_cached_without_generate(self):
        engine, pipeline, _ = self._make(8, 4, 4)
        second = engine.prepare_voice()
        self.assertTrue(second.cache_hit)
        self.assertEqual(pipeline.prepare_calls, 1)
        self.assertEqual(second.source, "prepare_reference")

    def test_cache_hit_resolve_time_is_not_initial_prepare_time(self):
        engine, _, _ = self._make(8, 4, 4)
        self.assertIsNotNone(engine._voice_artifacts)
        engine._voice_artifacts = dataclasses.replace(
            engine._voice_artifacts, initial_prepare_seconds=500.0
        )
        hit = engine.prepare_voice()
        self.assertTrue(hit.cache_hit)
        self.assertEqual(hit.initial_prepare_seconds, 500.0)
        self.assertLess(hit.resolve_seconds, 100.0)

    def test_clear_voice_cache_invalidates_existing_instance(self):
        engine, pipeline, _ = self._make(8, 4, 4)
        self.assertEqual(pipeline.prepare_calls, 1)
        clear_voice_cache()
        report = engine.prepare_voice()
        self.assertFalse(report.cache_hit)
        self.assertEqual(pipeline.prepare_calls, 2)
        self.assertGreater(report.initial_prepare_seconds, 0.0)

    def test_public_artifacts_are_owned_ov_tensor_copies_across_instances(self):
        model = self._create_model("provided-artifacts")
        speaker = ov.Tensor(np.zeros(8, dtype=np.float32))
        codes = ov.Tensor(np.zeros((1, 65, 16), dtype=np.int64))
        pipelines = [FakePipeline(8, 4, marker=0), FakePipeline(8, 4, marker=0)]
        pipeline_index = 0

        def pipeline_factory(owner):
            nonlocal pipeline_index
            result = pipelines[pipeline_index]
            pipeline_index += 1
            return result

        engine = StreamingTTS(
            model_dir=model,
            device="CPU",
            reference_text=streaming_tts.DEFAULT_REFERENCE_TEXT,
            speaker_embedding=speaker,
            ref_codec_ids=codes,
            cache_dir=self.pipeline_cache,
            decoder_cache_dir=self.decoder_cache,
            pipeline_factory=pipeline_factory,
            decoder_factory=lambda owner: RecordingDecoder(),
        )
        speaker.data.fill(7)
        codes.data.fill(7)
        first = engine.prepare_voice()
        self.assertIsInstance(first.speaker_embedding, ov.Tensor)
        self.assertTrue(np.all(first.speaker_embedding.data == 0))
        self.assertTrue(np.all(first.ref_codec_ids.data == 0))

        first.speaker_embedding.data.fill(9)
        first.ref_codec_ids.data.fill(9)
        second_engine = StreamingTTS(
            model_dir=model,
            device="CPU",
            reference_text=streaming_tts.DEFAULT_REFERENCE_TEXT,
            speaker_embedding=ov.Tensor(np.zeros(8, dtype=np.float32)),
            ref_codec_ids=ov.Tensor(np.zeros((1, 65, 16), dtype=np.int64)),
            cache_dir=self.pipeline_cache,
            decoder_cache_dir=self.decoder_cache,
            pipeline_factory=pipeline_factory,
            decoder_factory=lambda owner: RecordingDecoder(),
        )
        second = second_engine.prepare_voice()
        self.assertIsInstance(second.ref_codec_ids, ov.Tensor)
        self.assertTrue(np.all(second.speaker_embedding.data == 0))
        self.assertTrue(np.all(second.ref_codec_ids.data == 0))
        self.assertEqual(pipelines[1].prepare_calls, 0)

    def test_custom_reference_without_text_is_rejected_before_model_load(self):
        reference = self._create_reference()
        factory_calls = []

        def factory(owner):
            factory_calls.append(owner)
            return FakePipeline(8, 4)

        with self.assertRaisesRegex(ValueError, "exact reference_text"):
            StreamingTTS(
                reference_audio=reference,
                reference_text=None,
                prepare=False,
                pipeline_factory=factory,
            )
        self.assertEqual(factory_calls, [])

    def test_reference_content_change_with_same_mtime_and_size_invalidates(self):
        model = self._create_model("reference-content")
        reference = self._create_reference(data=b"AAAA")
        pipeline = FakePipeline(8, 4, marker=1)
        with mock.patch.object(StreamingTTS, "_load_reference_tensor", return_value=object()):
            engine = StreamingTTS(
                model_dir=model,
                device="CPU",
                reference_audio=reference,
                reference_text="reference transcript",
                cache_dir=self.pipeline_cache,
                decoder_cache_dir=self.decoder_cache,
                pipeline_factory=lambda owner: pipeline,
                decoder_factory=lambda owner: RecordingDecoder(),
            )
            first_key = engine._voice_key
            pipeline.marker = 2
            pipeline.ref_codes = pipeline._reference_codes(65, 2)
            self._rewrite_preserving_metadata(reference, b"BBBB")
            second = engine.prepare_voice()
        self.assertFalse(second.cache_hit)
        self.assertNotEqual(first_key, engine._voice_key)
        self.assertEqual(pipeline.prepare_calls, 2)
        self.assertEqual(second.ref_codec_ids.data[0, 0, 0], 1200)

    def test_model_change_during_prepare_uses_new_pipeline_and_never_new_key_stale_artifact(self):
        model = self._create_model("racing-model")
        weights = model / "weights.bin"
        reference = self._create_reference()
        old_pipeline = FakePipeline(8, 4, marker=1)
        new_pipeline = FakePipeline(8, 4, marker=2)
        pipelines = iter((old_pipeline, new_pipeline))
        factory_calls = []
        decoders = []

        def factory(owner):
            factory_calls.append(owner)
            return next(pipelines)

        def decoder_factory(owner):
            decoder = RecordingDecoder()
            decoders.append(decoder)
            return decoder

        with mock.patch.object(StreamingTTS, "_load_reference_tensor", return_value=object()):
            engine = StreamingTTS(
                model_dir=model,
                device="CPU",
                reference_audio=reference,
                reference_text="before change",
                cache_dir=self.pipeline_cache,
                decoder_cache_dir=self.decoder_cache,
                pipeline_factory=factory,
                decoder_factory=decoder_factory,
            )
            self.assertEqual(len(decoders), 1)
            engine.reference_text = "after change"

            def mutate_during_prepare(pipeline):
                pipeline.ref_codes = pipeline._reference_codes(65, 9)
                before, after = self._rewrite_preserving_metadata(weights, b"B" * 4096)
                self.assertEqual(before.st_size, after.st_size)
                self.assertEqual(before.st_mtime_ns, after.st_mtime_ns)

            before_signature = _file_change_signature(weights)
            old_pipeline.prepare_hook = mutate_during_prepare
            report = engine.prepare_voice()
            after_signature = _file_change_signature(weights)
            self.assertNotEqual(before_signature, after_signature)
            engine._ensure_decoder(report.ref_codec_ids, engine._voice_key)

        self.assertEqual(len(factory_calls), 2)
        self.assertEqual(old_pipeline.prepare_calls, 2)
        self.assertEqual(new_pipeline.prepare_calls, 1)
        self.assertEqual(len(decoders), 2)
        self.assertEqual(report.ref_codec_ids.data[0, 0, 0], 1200)
        cached = streaming_tts._VOICE_CACHE[engine._voice_key]
        self.assertEqual(cached.ref_codec_ids.data[0, 0, 0], 1200)

    def test_device_properties_and_model_path_rebuild_pipeline_and_decoder(self):
        model_a = self._create_model("model-a")
        model_b = self._create_model("model-b")
        reference = self._create_reference()
        created_pipelines = []
        created_decoders = []

        def pipeline_factory(owner):
            pipeline = FakePipeline(8, 4, marker=len(created_pipelines) + 1)
            created_pipelines.append(pipeline)
            return pipeline

        def decoder_factory(owner):
            decoder = RecordingDecoder()
            created_decoders.append(decoder)
            return decoder

        with mock.patch.object(StreamingTTS, "_load_reference_tensor", return_value=object()):
            engine = StreamingTTS(
                model_dir=model_a,
                device="CPU",
                reference_audio=reference,
                reference_text="reference transcript",
                cache_dir=self.pipeline_cache,
                decoder_cache_dir=self.decoder_cache,
                pipeline_factory=pipeline_factory,
                decoder_factory=decoder_factory,
            )
            self.assertEqual(len(created_pipelines), 1)

            engine.device = "GPU"
            report = engine.prepare_voice()
            engine._ensure_decoder(report.ref_codec_ids, engine._voice_key)
            self.assertEqual(len(created_pipelines), 2)
            self.assertEqual(len(created_decoders), 2)

            engine.pipeline_properties["PERFORMANCE_HINT"] = "THROUGHPUT"
            report = engine.prepare_voice()
            engine._ensure_decoder(report.ref_codec_ids, engine._voice_key)
            self.assertEqual(len(created_pipelines), 3)
            self.assertEqual(len(created_decoders), 3)

            engine.model_dir = model_b
            report = engine.prepare_voice()
            engine._ensure_decoder(report.ref_codec_ids, engine._voice_key)

        self.assertEqual(
            [pipeline.marker for pipeline in created_pipelines], [1, 2, 3, 4]
        )
        self.assertEqual(len(created_decoders), 4)

    def test_model_fingerprint_never_hashes_model_payloads(self):
        model = self._create_model("metadata-only-model")
        engine = StreamingTTS(
            model_dir=model,
            device="CPU",
            cache_dir=self.pipeline_cache,
            decoder_cache_dir=self.decoder_cache,
            prepare=False,
            pipeline_factory=lambda owner: FakePipeline(8, 4),
            decoder_factory=lambda owner: RecordingDecoder(),
        )
        with mock.patch.object(
            streaming_tts, "_sha256_file", side_effect=AssertionError("model was read")
        ):
            fingerprint = engine._model_fingerprint(model)
        self.assertIsInstance(fingerprint, str)

    def test_genai_root_accepts_parent_or_package_and_requires_fresh_import(self):
        parent_a, package_a = self._create_genai_package("stream-genai-a")
        _, package_b = self._create_genai_package("stream-genai-b")
        resolved_parent, resolved_package = StreamingTTS._resolve_genai_root(parent_a)
        self.assertEqual(resolved_parent, parent_a.resolve())
        self.assertEqual(resolved_package, package_a.resolve())
        _, by_package = StreamingTTS._resolve_genai_root(package_a)
        self.assertEqual(by_package, package_a.resolve())

        loaded = types.ModuleType("openvino_genai")
        loaded.__file__ = str(package_a / "__init__.py")
        with mock.patch.dict(sys.modules, {"openvino_genai": loaded}):
            with self.assertRaisesRegex(GenAIBackendError, "already imported"):
                StreamingTTS(
                    genai_root=package_b,
                    prepare=False,
                    pipeline_factory=lambda owner: FakePipeline(8, 4),
                )

    def test_explicit_genai_root_is_used_before_first_import(self):
        parent, package = self._create_genai_package("selectable-stream-genai")
        (package / "__init__.py").write_text(
            "class Text2SpeechPipeline:\n"
            "    def __init__(self, *args, **kwargs):\n"
            "        pass\n"
            "    def generate_codec_stream(self, *args, **kwargs):\n"
            "        return None\n",
            encoding="utf-8",
        )
        model = self._create_model("selectable-genai-model")
        missing = object()
        original = sys.modules.pop("openvino_genai", missing)
        original_path = list(sys.path)
        try:
            with mock.patch.object(StreamingTTS, "_prepare_genai_dll_paths", return_value=None):
                engine = StreamingTTS(
                    model_dir=model,
                    device="CPU",
                    genai_root=parent,
                    cache_dir=self.pipeline_cache,
                    decoder_cache_dir=self.decoder_cache,
                    prepare=False,
                    decoder_factory=lambda owner: RecordingDecoder(),
                )
            self.assertEqual(engine.genai_package_dir, package.resolve())
            self.assertEqual(
                Path(sys.modules["openvino_genai"].__file__).resolve().parent,
                package.resolve(),
            )
            self.assertEqual(sys.path[0], str(parent.resolve()))
        finally:
            sys.path[:] = original_path
            sys.modules.pop("openvino_genai", None)
            if original is not missing:
                sys.modules["openvino_genai"] = original

    def test_default_legacy_package_error_is_actionable(self):
        model = self._create_model("legacy-genai-model")
        legacy = types.ModuleType("openvino_genai")
        legacy.__file__ = str(self.temp_root / "runtime" / "openvino_genai" / "__init__.py")

        class LegacyPipeline:
            def __init__(self, *args, **kwargs):
                pass

        legacy.Text2SpeechPipeline = LegacyPipeline
        with mock.patch.dict(sys.modules, {"openvino_genai": legacy}):
            with self.assertRaisesRegex(
                NativeStreamingUnavailable, "genai-build-msvc-deps"
            ):
                StreamingTTS(
                    model_dir=model,
                    device="CPU",
                    local_genai=False,
                    cache_dir=self.pipeline_cache,
                    decoder_cache_dir=self.decoder_cache,
                    prepare=False,
                    decoder_factory=lambda owner: RecordingDecoder(),
                )

    def test_npu_limit_includes_generation_overrides_and_no_pcm_is_delivered(self):
        model = self._create_model("npu-limit")
        pipeline = FakePipeline(8, 4)
        delivered = []
        with mock.patch.object(StreamingTTS, "_load_reference_tensor", return_value=object()):
            engine = StreamingTTS(
                model_dir=model,
                device="CPU",
                pipeline_properties={
                    "MODEL_PROPERTIES": {"talker_model": {"TTS_DEVICE": "NPU"}}
                },
                generation_config_overrides={"max_new_tokens": 257},
                cache_dir=self.pipeline_cache,
                decoder_cache_dir=self.decoder_cache,
                prepare=False,
                pipeline_factory=lambda owner: pipeline,
                decoder_factory=lambda owner: RecordingDecoder(),
            )
            with self.assertRaisesRegex(ValueError, "validated cap of 256"):
                engine.generate_stream("超限", lambda pcm: delivered.append(pcm))
            self.assertEqual(delivered, [])
            self.assertEqual(pipeline.native_calls, 0)
            self.assertEqual(pipeline.prepare_calls, 0)

            result = engine.generate_stream(
                "显式较小上限", lambda pcm: delivered.append(pcm), max_new_tokens=128
            )
        self.assertEqual(pipeline.last_config.max_new_tokens, 128)
        self.assertEqual(result.emitted_samples, 8 * CODEC_FRAME_SAMPLES)

    def test_default_max_new_tokens_is_256(self):
        model = self._create_model("default-token-limit")
        pipeline = FakePipeline(8, 4)
        with mock.patch.object(StreamingTTS, "_load_reference_tensor", return_value=object()):
            engine = StreamingTTS(
                model_dir=model,
                device="CPU",
                cache_dir=self.pipeline_cache,
                decoder_cache_dir=self.decoder_cache,
                prepare=False,
                pipeline_factory=lambda owner: pipeline,
                decoder_factory=lambda owner: RecordingDecoder(),
            )
            engine.generate_stream("默认上限", lambda pcm: None)
        self.assertEqual(pipeline.last_config.max_new_tokens, 256)

    def test_callback_exception_returns_error_result_with_both_sample_counts(self):
        engine, _, _ = self._make(80, 4, 4)
        delivered = 0

        def on_pcm(pcm):
            nonlocal delivered
            delivered += len(pcm)
            if delivered >= 3 * 4 * CODEC_FRAME_SAMPLES:
                raise RuntimeError("consumer failed")

        failed = engine.generate_stream("回调失败", on_pcm)
        self.assertEqual(failed.status, "error")
        self.assertEqual(failed.stop_reason, "error")
        self.assertEqual(failed.error_stage, "callback")
        self.assertEqual(failed.error_type, "RuntimeError")
        self.assertIn("consumer failed", failed.error)
        self.assertEqual(failed.emitted_samples, delivered)
        self.assertEqual(failed.acknowledged_samples, 2 * 4 * CODEC_FRAME_SAMPLES)
        self.assertLess(failed.acknowledged_samples, failed.emitted_samples)

        # A callback failure must not leave the request or decoder queue wedged.
        again = engine.generate_stream("恢复", lambda pcm: None)
        self.assertFalse(again.cancelled)
        self.assertEqual(again.emitted_samples, 80 * CODEC_FRAME_SAMPLES)

    def test_decoder_waveform_copy_handles_ndarray_and_memoryview(self):
        expected = np.arange(12, dtype=np.float32).reshape(1, 1, 12)
        direct = _own_array(expected, np.float32)
        buffered = _own_array(memoryview(expected), np.float32)
        self.assertEqual(direct.shape, (1, 1, 12))
        self.assertEqual(buffered.shape, (1, 1, 12))
        np.testing.assert_array_equal(direct.reshape(-1), buffered.reshape(-1))
        self.assertTrue(np.isfinite(direct).all())

    def test_callback_false_cancels_irreversible_output_without_deadlock(self):
        engine, _, _ = self._make(80, 4, 4)
        delivered = []

        def on_pcm(pcm):
            delivered.append(len(pcm))
            return False

        result = engine.generate_stream("取消", on_pcm)
        self.assertEqual(result.status, "cancelled")
        self.assertEqual(result.stop_reason, "cancelled")
        self.assertIsNone(result.error)
        self.assertTrue(result.cancelled)
        self.assertEqual(delivered, [4 * CODEC_FRAME_SAMPLES])
        self.assertEqual(result.emitted_samples, 4 * CODEC_FRAME_SAMPLES)

        second = engine.generate_stream("再次取消", on_pcm)
        self.assertEqual(second.status, "cancelled")
        self.assertTrue(second.cancelled)
        self.assertEqual(len(delivered), 2)

    def test_prepare_voice_is_nonblocking_busy_during_generation(self):
        engine, _, _ = self._make(80, 4, 4)
        callback_entered = threading.Event()
        release_callback = threading.Event()
        generation_result = []
        preparation_result = []

        def on_pcm(pcm):
            callback_entered.set()
            release_callback.wait(timeout=2.0)
            return False

        def generate():
            generation_result.append(engine.generate_stream("并发准备", on_pcm))

        def prepare():
            started = time.perf_counter()
            try:
                engine.prepare_voice()
            except BaseException as exc:  # noqa: BLE001 - propagated after join
                preparation_result.append((exc, time.perf_counter() - started))

        generation_thread = threading.Thread(target=generate, daemon=True)
        generation_thread.start()
        self.assertTrue(callback_entered.wait(timeout=2.0))
        prepare_thread = threading.Thread(target=prepare, daemon=True)
        prepare_thread.start()
        prepare_thread.join(timeout=1.0)
        release_callback.set()
        generation_thread.join(timeout=2.0)

        self.assertFalse(prepare_thread.is_alive())
        self.assertFalse(generation_thread.is_alive())
        self.assertEqual(len(preparation_result), 1)
        self.assertIsInstance(preparation_result[0][0], StreamingSessionBusy)
        self.assertLess(preparation_result[0][1], 1.0)
        self.assertEqual(generation_result[0].status, "cancelled")

    def test_prepare_voice_reentry_from_callback_returns_busy(self):
        engine, _, _ = self._make(80, 4, 4)
        reentry_errors = []

        def on_pcm(pcm):
            try:
                engine.prepare_voice()
            except BaseException as exc:  # noqa: BLE001 - checked after join
                reentry_errors.append(exc)
            return False

        holder = []
        worker = threading.Thread(
            target=lambda: holder.append(engine.generate_stream("回调重入", on_pcm)),
            daemon=True,
        )
        worker.start()
        worker.join(timeout=2.0)
        self.assertFalse(worker.is_alive(), "callback prepare_voice reentry deadlocked")
        self.assertEqual(len(reentry_errors), 1)
        self.assertIsInstance(reentry_errors[0], StreamingSessionBusy)
        self.assertEqual(holder[0].status, "cancelled")

    def test_full_queue_cancellation_finishes_and_next_request_recovers(self):
        engine, _, _ = self._make(160, 4, 4, queue_maxsize=4)
        holder = []

        def on_pcm(pcm):
            time.sleep(0.02)
            return False

        worker = threading.Thread(
            target=lambda: holder.append(engine.generate_stream("队列满取消", on_pcm)),
            daemon=True,
        )
        worker.start()
        worker.join(timeout=2.0)
        self.assertFalse(worker.is_alive(), "queue-full cancellation deadlocked")
        self.assertEqual(holder[0].status, "cancelled")

        recovered = engine.generate_stream("恢复请求", lambda pcm: None)
        self.assertEqual(recovered.status, "ok")
        self.assertEqual(recovered.emitted_samples, 160 * CODEC_FRAME_SAMPLES)

    def test_max_tokens_and_unknown_stop_reasons_are_incomplete(self):
        engine, pipeline, _ = self._make(16, 4, 4)
        for stop_reason in ("max_new_tokens", "unexpected_reason"):
            with self.subTest(stop_reason=stop_reason):
                pipeline.native_stop_reason = stop_reason
                result = engine.generate_stream("截断状态", lambda pcm: None)
                self.assertEqual(result.status, "incomplete")
                self.assertEqual(result.stop_reason, stop_reason)
                self.assertFalse(result.cancelled)
                self.assertIsNone(result.error)

    def test_decoder_failure_returns_error_result(self):
        engine, _, _ = self._make(80, 4, 4, fail_decode=True)
        result = engine.generate_stream("解码失败", lambda pcm: None)
        self.assertEqual(result.status, "error")
        self.assertEqual(result.stop_reason, "error")
        self.assertEqual(result.error_stage, "decode")
        self.assertEqual(result.error_type, "RuntimeError")
        self.assertIn("decoder failed", result.error)
        self.assertEqual(result.emitted_samples, 0)
        self.assertEqual(result.acknowledged_samples, 0)

    def test_native_generation_failure_returns_error_result(self):
        engine, pipeline, _ = self._make(80, 4, 4)
        pipeline.native_exception = RuntimeError("native generation failed")
        result = engine.generate_stream("生成失败", lambda pcm: None)
        self.assertEqual(result.status, "error")
        self.assertEqual(result.stop_reason, "error")
        self.assertEqual(result.error_stage, "native")
        self.assertEqual(result.error_type, "RuntimeError")
        self.assertIn("native generation failed", result.error)
        self.assertEqual(result.emitted_samples, 0)
        self.assertEqual(result.acknowledged_samples, 0)

    def test_nonfinite_chunk_is_rejected(self):
        engine, _, _ = self._make(80, 4, 4, nonfinite=True)
        delivered = []
        result = engine.generate_stream("坏音频", lambda pcm: delivered.append(pcm))
        self.assertEqual(delivered, [])
        self.assertEqual(result.status, "error")
        self.assertEqual(result.error_stage, "nonfinite")
        self.assertEqual(result.emitted_samples, 0)
        self.assertEqual(result.acknowledged_samples, 0)


if __name__ == "__main__":
    unittest.main()
