"""Unit tests for Phase 1 Offline Visual Assistant pipeline."""

import sys
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import AudioConfig, VisionConfig, VLMConfig  # noqa: E402
from audio import TextToSpeech  # noqa: E402
from audio.stt import _load_wav_float32  # noqa: E402
from vision.frame_processor import (  # noqa: E402
    FrameMode,
    FrameProcessor,
    center_crop_roi,
    resize_with_pad,
    select_frame_mode,
)
from vlm.smolvlm_client import SmolVLMClient, build_openai_payload  # noqa: E402
from main import run_single_turn  # noqa: E402


class TestFrameProcessing(unittest.TestCase):
    def test_select_frame_mode_routes_ocr_queries(self) -> None:
        self.assertEqual(
            select_frame_mode("What is the expiration date on this medicine bottle?"),
            FrameMode.READ_TEXT,
        )
        self.assertEqual(
            select_frame_mode("Is the crosswalk clear ahead of me?"),
            FrameMode.SCENE,
        )

    def test_resize_with_pad_produces_square_output(self) -> None:
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        out = resize_with_pad(img, 448)
        self.assertEqual(out.shape, (448, 448, 3))

    def test_center_crop_roi_preserves_center_pixels(self) -> None:
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        img[360, 640] = (42, 99, 200)
        crop = center_crop_roi(img, 448)
        self.assertEqual(crop.shape, (448, 448, 3))
        self.assertEqual(tuple(crop[224, 224]), (42, 99, 200))


class TestPipelineEndToEndMock(unittest.TestCase):
    def test_mock_turn_and_openai_payload(self) -> None:
        vision_cfg = VisionConfig(target_size=448)
        vlm_cfg = VLMConfig(backend="mock", max_tokens=32)
        audio_cfg = AudioConfig(stt_backend="typed", tts_backend="print")

        processor = FrameProcessor(vision_cfg)
        vlm = SmolVLMClient(vlm_cfg)
        tts = TextToSpeech(audio_cfg)

        frame = np.full((720, 1280, 3), 128, dtype=np.uint8)
        answer, metrics = run_single_turn(
            question="Read the expiration date on this bottle",
            raw_frame_bgr=frame,
            processor=processor,
            vlm=vlm,
            tts=tts,
            stt_ms=120.0,
        )

        self.assertIn("Mock read_text", answer)
        self.assertEqual(metrics.frame_mode, FrameMode.READ_TEXT)
        self.assertGreater(metrics.total_ms, 120.0)

        processed = processor.preprocess(frame, FrameMode.SCENE)
        payload = build_openai_payload(processed, "What is ahead?", vlm_cfg)
        self.assertEqual(payload["max_tokens"], 32)
        self.assertEqual(len(payload["messages"]), 2)

    def test_load_wav_float32_reads_pcm16_mono(self) -> None:
        samples = np.array([0, 16384, -16384, 32767], dtype=np.int16)
        with tempfile.TemporaryDirectory() as tmp_dir:
            wav_path = Path(tmp_dir) / "test.wav"
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(samples.tobytes())
            audio = _load_wav_float32(wav_path)
        self.assertEqual(audio.dtype, np.float32)
        self.assertEqual(audio.shape, (4,))
        self.assertAlmostEqual(float(audio[1]), 0.5, places=4)


if __name__ == "__main__":
    unittest.main()
