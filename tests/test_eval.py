"""Unit tests for the VizWiz-VQA and SANPO evaluation suite."""

import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import VLMConfig, VisionConfig  # noqa: E402
from eval.eval_sanpo import (  # noqa: E402
    find_hallucinated_obstacles,
    parse_nav_json,
    summarize_sanpo,
    SanpoPrediction,
)
from eval.eval_vizwiz import (  # noqa: E402
    evaluate_sample,
    summarize_vizwiz,
    vizwiz_soft_accuracy,
)
from eval.hybrid_pipeline import (  # noqa: E402
    OcrExtraction,
    OptionalOcrEngine,
    Route,
    check_image_quality,
    pair_spatial_dates,
    try_regex_fast_path,
)
from vision.frame_processor import FrameProcessor  # noqa: E402
from vlm.smolvlm_client import SmolVLMClient  # noqa: E402


class TestVizWizEval(unittest.TestCase):
    def test_soft_accuracy_matches_consensus(self) -> None:
        gts = ["unanswerable", "unanswerable", "unanswerable", "yes"]
        self.assertEqual(vizwiz_soft_accuracy("unanswerable", gts), 1.0)
        self.assertAlmostEqual(vizwiz_soft_accuracy("yes", gts), 1.0 / 3.0)

    def test_expiry_regex_skips_mfg_only_labels(self) -> None:
        mfg_only = "MFG DATE: 01/2025\nBATCH: A12"
        self.assertIsNone(try_regex_fast_path(mfg_only, "What is the expiration date?"))

        with_exp = "MFG: 01/2025\nEXP:\n08/2027"
        self.assertEqual(
            try_regex_fast_path(with_exp, "What is the expiration date?"),
            "08/2027",
        )

    def test_spatial_date_pairing_handles_unaligned_exp_and_mfg(self) -> None:
        # Simulate two unaligned columns: MFG on left, EXP on right, dates shifted below
        boxes = [
            (50.0, 100.0, 20.0, "MFG"),
            (250.0, 100.0, 20.0, "EXP"),
            (60.0, 130.0, 20.0, "03/2025"),
            (260.0, 132.0, 20.0, "09/2027"),
        ]
        paired = pair_spatial_dates(boxes)
        self.assertEqual(paired.mfg_date, "03/2025")
        self.assertEqual(paired.exp_date, "09/2027")

    def test_spatial_date_pairing_on_dot_matrix_jar_label(self) -> None:
        # Mirrors the exact jar photo: Mfg. Date: JAN.2025 / Exp. Date: OEC.2025 (same-year months)
        boxes = [
            (100.0, 500.0, 20.0, "Batch No:"),
            (320.0, 495.0, 22.0, "CAK2501J"),
            (100.0, 530.0, 20.0, "Mfg. Date:"),
            (320.0, 526.0, 22.0, "JAN.2025"),
            (100.0, 560.0, 20.0, "Exp. Date:"),
            (320.0, 558.0, 22.0, "OEC.2025"),
            (100.0, 590.0, 20.0, "MRP:"),
        ]
        paired = pair_spatial_dates(boxes)
        self.assertEqual(paired.mfg_date, "JAN.2025")
        self.assertEqual(paired.exp_date, "DEC.2025")

    def test_choice_tag_and_headline_ocr_fast_paths(self) -> None:
        self.assertEqual(
            try_regex_fast_path("Herbal Essences Conditioner 400ml", "Is this shampoo or conditioner?"),
            "conditioner",
        )
        # Ambiguous/multi-line titles and serials escalate to Route B instead of raw OCR dump
        self.assertIsNone(try_regex_fast_path("Tag #1545", "What is the tag number?"))
        ext = OcrExtraction(
            full_text="Dog Years\nA Memoir\nMark Doty\n250 pages",
            top_headline="Dog Years",
            mean_confidence=0.91,
        )
        self.assertIsNone(try_regex_fast_path(ext, "What is the title of this book?"))

    def test_dark_and_blur_gate_refuses_unanswerable(self) -> None:
        blurry = np.full((480, 640, 3), 120, dtype=np.uint8)
        dark = np.zeros((480, 640, 3), dtype=np.uint8)
        self.assertFalse(check_image_quality(dark).is_usable)

        processor = FrameProcessor(VisionConfig(target_size=512))
        ocr = OptionalOcrEngine()
        vlm = SmolVLMClient(VLMConfig(backend="mock"))

        pred = evaluate_sample(
            blurry,
            "What is the expiration date?",
            processor,
            ocr,
            vlm,
            blur_threshold=30.0,
        )
        self.assertEqual(pred.route, Route.REFUSED_QUALITY)
        self.assertTrue(pred.refused)

        summary = summarize_vizwiz([(pred, ["unanswerable", "unanswerable", "unanswerable"], False)])
        self.assertEqual(summary.unanswerable_refusal_rate, 1.0)


class TestSanpoEval(unittest.TestCase):
    def test_nav_json_and_hallucination_detection(self) -> None:
        raw = '```json\n{"hazard": true, "direction": "left", "summary": "Pole and car ahead on the left."}\n```'
        hazard, direction, summary = parse_nav_json(raw)
        self.assertTrue(hazard)
        self.assertEqual(direction, "left")

        hallucinated = find_hallucinated_obstacles(summary, gt_obstacles=["pole"])
        self.assertEqual(hallucinated, ["car"])

        s = summarize_sanpo([
            (SanpoPrediction(True, "left", summary, 120.0, hallucinated), True, "left"),
        ])
        self.assertEqual(s.hazard_recall, 1.0)
        self.assertEqual(s.hallucination_rate, 1.0)
        self.assertEqual(s.direction_accuracy, 1.0)


if __name__ == "__main__":
    unittest.main()
