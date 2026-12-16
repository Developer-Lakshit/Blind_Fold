"""SANPO / navigation benchmark evaluating hazard recall and hallucination rate.

Expects a JSON manifest of frames:
[
  {
    "image": "frame_001.jpg",
    "question": "Is the path ahead clear?",
    "hazard": true,
    "direction": "left",
    "obstacles": ["pole", "curb"]
  }
]
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys
import time

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import VLMConfig, VisionConfig  # noqa: E402
from vision.frame_processor import FrameMode, FrameProcessor  # noqa: E402
from vlm.smolvlm_client import SmolVLMClient  # noqa: E402


COMMON_OBSTACLE_TERMS = (
    "car", "vehicle", "truck", "bus", "bike", "bicycle", "motorcycle",
    "pole", "post", "bollard", "curb", "step", "stairs", "staircase",
    "person", "pedestrian", "cone", "barrier", "fence", "wall", "tree",
    "puddle", "hole", "sign", "bench", "trash", "bin", "scooter",
)


@dataclass(frozen=True)
class SanpoPrediction:
    pred_hazard: bool
    pred_direction: str
    summary: str
    latency_ms: float
    hallucinated_terms: list[str]


@dataclass(frozen=True)
class SanpoSummary:
    total: int
    hazard_recall: float
    hazard_precision: float
    hallucination_rate: float
    direction_accuracy: float
    mean_latency_ms: float
    p95_latency_ms: float


def parse_nav_json(raw_text: str) -> tuple[bool, str, str]:
    """Parse structured JSON hazard output from the VLM, with graceful fallback."""
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?|```$", "", cleaned, flags=re.MULTILINE).strip()
    m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            return (
                bool(obj.get("hazard", False)),
                str(obj.get("direction", "none")).lower(),
                str(obj.get("summary", cleaned)),
            )
        except json.JSONDecodeError:
            pass
    lower = cleaned.lower()
    inferred_hazard = any(
        w in lower for w in ("caution", "hazard", "obstacle", "careful", "blocked")
    )
    return inferred_hazard, "none", cleaned


def find_hallucinated_obstacles(
    summary_text: str,
    gt_obstacles: list[str],
) -> list[str]:
    """Detect obstacle words mentioned by the VLM that are absent from ground truth."""
    gt_lower = {o.lower().strip() for o in gt_obstacles}
    text_lower = summary_text.lower()
    hallucinated: list[str] = []
    for term in COMMON_OBSTACLE_TERMS:
        if re.search(rf"\b{re.escape(term)}s?\b", text_lower):
            if not any(term in g or g in term for g in gt_lower):
                hallucinated.append(term)
    return hallucinated


def evaluate_sanpo_sample(
    image_bgr: np.ndarray,
    question: str,
    gt_obstacles: list[str],
    processor: FrameProcessor,
    vlm: SmolVLMClient,
) -> SanpoPrediction:
    start = time.perf_counter()
    processed = processor.preprocess(image_bgr, FrameMode.SCENE)
    prompt = (
        f"{question}\n"
        'Respond ONLY with JSON: {"hazard": true|false, "direction": "left"|"right"|"ahead"|"none", '
        '"summary": "<1 short sentence mentioning only clearly visible paths, curbs, poles, or obstacles>"}.'
    )
    resp = vlm.infer(processed, prompt)
    elapsed = (time.perf_counter() - start) * 1000.0
    hazard, direction, summary = parse_nav_json(resp.text)
    hallucinated = find_hallucinated_obstacles(summary, gt_obstacles)
    return SanpoPrediction(
        pred_hazard=hazard,
        pred_direction=direction,
        summary=summary,
        latency_ms=elapsed,
        hallucinated_terms=hallucinated,
    )


def summarize_sanpo(
    records: list[tuple[SanpoPrediction, bool, str]],
) -> SanpoSummary:
    if not records:
        raise ValueError("No SANPO records evaluated.")

    tp = sum(1 for p, gt_haz, _ in records if p.pred_hazard and gt_haz)
    fp = sum(1 for p, gt_haz, _ in records if p.pred_hazard and not gt_haz)
    fn = sum(1 for p, gt_haz, _ in records if not p.pred_hazard and gt_haz)

    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    halluc_rate = sum(1 for p, _, _ in records if p.hallucinated_terms) / len(records)

    dir_cases = [(p, gt_dir) for p, gt_haz, gt_dir in records if gt_haz and gt_dir != "none"]
    dir_acc = (
        sum(1 for p, gt_dir in dir_cases if p.pred_direction == gt_dir.lower()) / len(dir_cases)
        if dir_cases
        else 1.0
    )

    latencies = np.array([p.latency_ms for p, _, _ in records], dtype=np.float64)
    return SanpoSummary(
        total=len(records),
        hazard_recall=recall,
        hazard_precision=precision,
        hallucination_rate=halluc_rate,
        direction_accuracy=dir_acc,
        mean_latency_ms=float(np.mean(latencies)),
        p95_latency_ms=float(np.percentile(latencies, 95)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate navigation safety & hallucinations on SANPO frames.")
    parser.add_argument("--manifest", type=Path, required=True, help="JSON manifest of SANPO frames")
    parser.add_argument("--images-dir", type=Path, required=True, help="Directory with extracted SANPO frames")
    parser.add_argument("--limit", type=int, default=200, help="Max frames to evaluate")
    parser.add_argument("--vlm", choices=["llama_server", "transformers", "mock"], default="llama_server")
    parser.add_argument("--model-id", default="HuggingFaceTB/SmolVLM2-2.2B-Instruct")
    args = parser.parse_args()

    items = json.loads(args.manifest.read_text(encoding="utf-8"))[: args.limit]
    processor = FrameProcessor(VisionConfig(target_size=512))
    vlm = SmolVLMClient(VLMConfig(backend=args.vlm, model_id=args.model_id, max_tokens=48))

    records: list[tuple[SanpoPrediction, bool, str]] = []
    for item in items:
        img = cv2.imread(str(args.images_dir / item["image"]))
        if img is None:
            continue
        pred = evaluate_sanpo_sample(
            img,
            item.get("question", "Is the path ahead clear?"),
            item.get("obstacles", []),
            processor,
            vlm,
        )
        records.append((pred, bool(item.get("hazard", False)), str(item.get("direction", "none"))))

    summary = summarize_sanpo(records)
    print("\n=== SANPO Navigation Benchmark Summary ===")
    print(f"Frames evaluated   : {summary.total}")
    print(f"Hazard recall      : {summary.hazard_recall * 100:.2f}%")
    print(f"Hazard precision   : {summary.hazard_precision * 100:.2f}%")
    print(f"Hallucination rate : {summary.hallucination_rate * 100:.2f}%")
    print(f"Direction accuracy : {summary.direction_accuracy * 100:.2f}%")
    print(f"Latency (ms)       : mean={summary.mean_latency_ms:.0f} p95={summary.p95_latency_ms:.0f}")


if __name__ == "__main__":
    main()
