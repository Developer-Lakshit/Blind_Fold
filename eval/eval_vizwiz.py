"""VizWiz-VQA evaluation script for the hybrid OCR + Text-LLM + VLM accessibility router.

Measures:
- Strict VizWiz-VQA consensus accuracy: min(1.0, exact_matches / 3.0)
- Relaxed (token-contained) accuracy for spoken phrasing comparison
- OCR zero-VLM solve rate (% of text queries resolved purely in Route A / Route B)
- Unanswerable refusal rate vs. false refusal rate on answerable images
- Mean / p50 / p95 latency (ms)
"""

from __future__ import annotations

import argparse
from collections import Counter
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
from eval.hybrid_pipeline import (  # noqa: E402
    EvalPrediction,
    OptionalOcrEngine,
    Route,
    check_image_quality,
    is_refusal_answer,
    is_text_intent,
    try_regex_fast_path,
)
from vision.frame_processor import FrameMode, FrameProcessor  # noqa: E402
from vlm.smolvlm_client import SmolVLMClient  # noqa: E402


_ARTICLES = {"a", "an", "the"}


def normalize_vqa_answer(text: str) -> str:
    """Normalize VQA answers following standard VQA/VizWiz evaluation rules."""
    cleaned = text.lower().strip()
    cleaned = re.sub(r"[^\w\s]", " ", cleaned)
    tokens = [t for t in cleaned.split() if t not in _ARTICLES]
    return " ".join(tokens)


def vizwiz_soft_accuracy(prediction: str, ground_truths: list[str]) -> float:
    """Compute VizWiz/VQA consensus accuracy: min(1.0, exact_matches / 3.0)."""
    norm_pred = normalize_vqa_answer(prediction)
    if not norm_pred or not ground_truths:
        return 0.0
    matches = sum(1 for gt in ground_truths if normalize_vqa_answer(gt) == norm_pred)
    return min(1.0, matches / 3.0)


def vizwiz_relaxed_accuracy(prediction: str, ground_truths: list[str]) -> float:
    """Relaxed accuracy checking if prediction and GT share full phrase containment."""
    norm_pred = normalize_vqa_answer(prediction)
    if not norm_pred or not ground_truths:
        return 0.0
    matches = 0
    for gt in ground_truths:
        norm_gt = normalize_vqa_answer(gt)
        if not norm_gt:
            continue
        if norm_gt == norm_pred or (len(norm_gt) >= 3 and norm_gt in norm_pred):
            matches += 1
    return min(1.0, matches / 3.0)


@dataclass(frozen=True)
class VizWizSummary:
    total: int
    vqa_accuracy: float
    relaxed_accuracy: float
    ocr_zero_vision_rate: float
    unanswerable_refusal_rate: float
    answerable_false_refusal_rate: float
    mean_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    route_counts: dict[str, int]


def evaluate_sample(
    image_bgr: np.ndarray,
    question: str,
    processor: FrameProcessor,
    ocr: OptionalOcrEngine,
    vlm: SmolVLMClient,
    blur_threshold: float,
) -> EvalPrediction:
    """Run one image+question through the upgraded hybrid router."""
    start = time.perf_counter()
    quality = check_image_quality(image_bgr, blur_threshold=blur_threshold)

    if not quality.is_usable:
        elapsed = (time.perf_counter() - start) * 1000.0
        return EvalPrediction(
            answer="unanswerable",
            route=Route.REFUSED_QUALITY,
            latency_ms=elapsed,
            blur_score=quality.blur_score,
            refused=True,
        )

    text_intent = is_text_intent(question)
    if text_intent:
        extraction = ocr.extract(image_bgr, enhance_small=True)
        if extraction.has_usable_text:
            fast_ans = try_regex_fast_path(extraction, question)
            if fast_ans is not None:
                elapsed = (time.perf_counter() - start) * 1000.0
                return EvalPrediction(
                    answer=fast_ans,
                    route=Route.ROUTE_A_REGEX,
                    latency_ms=elapsed,
                    blur_score=quality.blur_score,
                    refused=is_refusal_answer(fast_ans),
                )

            # Route B: True TEXT-ONLY inference (vision encoder stays completely off)
            prompt = (
                f"OCR text read from the item:\n{extraction.full_text}\n\n"
                f"Question: {question}\n"
                "Using the OCR text above, answer the question in 1-4 words (e.g. product/title/date/yes/no). "
                "If the OCR text is insufficient or unrelated to answer, reply: NEED_VISION"
            )
            resp = vlm.infer_text_only(prompt)
            if "need_vision" not in resp.text.lower():
                elapsed = (time.perf_counter() - start) * 1000.0
                return EvalPrediction(
                    answer=resp.text,
                    route=Route.ROUTE_B_OCR_TEXT,
                    latency_ms=elapsed,
                    blur_score=quality.blur_score,
                    refused=is_refusal_answer(resp.text),
                )

    processed = processor.preprocess(
        image_bgr,
        FrameMode.READ_TEXT if text_intent else FrameMode.SCENE,
    )
    prompt = (
        f"Question: {question}\n"
        "Give a direct 1-4 word answer if the main object, color, or text is visible. "
        "Reply 'unanswerable' ONLY if the image is completely unreadable, pitch dark, or cut off."
    )
    resp = vlm.infer(processed, prompt)
    elapsed = (time.perf_counter() - start) * 1000.0
    return EvalPrediction(
        answer=resp.text,
        route=Route.ROUTE_C_VISION,
        latency_ms=elapsed,
        blur_score=quality.blur_score,
        refused=is_refusal_answer(resp.text),
    )


def summarize_vizwiz(
    records: list[tuple[EvalPrediction, list[str], bool]],
) -> VizWizSummary:
    """Aggregate VizWiz accuracy, OCR offload rate, refusal rates, and latencies."""
    if not records:
        raise ValueError("No VizWiz records evaluated.")

    accs = [vizwiz_soft_accuracy(pred.answer, gts) for pred, gts, _ in records]
    relaxed = [vizwiz_relaxed_accuracy(pred.answer, gts) for pred, gts, _ in records]
    unans = [pred for pred, _, answerable in records if not answerable]
    ans = [pred for pred, _, answerable in records if answerable]

    unans_refusal = (
        sum(1 for p in unans if p.refused) / len(unans) if unans else 0.0
    )
    ans_false_refusal = (
        sum(1 for p in ans if p.refused) / len(ans) if ans else 0.0
    )

    counts = Counter(p.route.value for p, _, _ in records)
    zero_vision = (
        counts.get(Route.ROUTE_A_REGEX.value, 0)
        + counts.get(Route.ROUTE_B_OCR_TEXT.value, 0)
        + counts.get(Route.REFUSED_QUALITY.value, 0)
    ) / len(records)

    latencies = np.array([p.latency_ms for p, _, _ in records], dtype=np.float64)
    return VizWizSummary(
        total=len(records),
        vqa_accuracy=float(np.mean(accs)),
        relaxed_accuracy=float(np.mean(relaxed)),
        ocr_zero_vision_rate=zero_vision,
        unanswerable_refusal_rate=unans_refusal,
        answerable_false_refusal_rate=ans_false_refusal,
        mean_latency_ms=float(np.mean(latencies)),
        p50_latency_ms=float(np.percentile(latencies, 50)),
        p95_latency_ms=float(np.percentile(latencies, 95)),
        route_counts=dict(counts),
    )


def main() -> None:
    default_root = Path(__file__).resolve().parent / "data" / "vizwiz"
    parser = argparse.ArgumentParser(description="Evaluate hybrid pipeline on VizWiz-VQA.")
    parser.add_argument(
        "--annotations",
        type=Path,
        default=default_root / "val.json",
        help="Path to VizWiz val.json (default: eval/data/vizwiz/val.json)",
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=default_root / "val",
        help="Directory with VizWiz images (default: eval/data/vizwiz/val)",
    )
    parser.add_argument("--limit", type=int, default=250, help="Number of images to evaluate (200-300)")
    parser.add_argument("--vlm", choices=["llama_server", "transformers", "mock"], default="transformers")
    parser.add_argument("--model-id", default="HuggingFaceTB/SmolVLM2-2.2B-Instruct")
    parser.add_argument("--blur-threshold", type=float, default=30.0, help="Laplacian variance blur gate (0 disables)")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional JSON report path")
    args = parser.parse_args()

    items = json.loads(args.annotations.read_text(encoding="utf-8"))[: args.limit]
    processor = FrameProcessor(VisionConfig(target_size=512))
    ocr = OptionalOcrEngine()
    vlm_cfg = VLMConfig(
        backend=args.vlm,
        model_id=args.model_id,
        max_tokens=16,
        temperature=0.0,
        system_prompt=(
            "You are a concise visual assistant. Answer in 1 to 4 words only "
            "(no full sentences). If blurry, dark, or cut off, reply exactly: unanswerable"
        ),
    )
    vlm = SmolVLMClient(vlm_cfg)

    records: list[tuple[EvalPrediction, list[str], bool]] = []
    for idx, item in enumerate(items, start=1):
        img_path = args.images_dir / item["image"]
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        gts = [a["answer"] for a in item.get("answers", []) if "answer" in a]
        answerable = bool(item.get("answerable", 1))
        pred = evaluate_sample(img, item["question"], processor, ocr, vlm, args.blur_threshold)
        records.append((pred, gts, answerable))
        if idx % 25 == 0:
            print(f"Evaluated {idx}/{len(items)}...")

    summary = summarize_vizwiz(records)
    print("\n=== VizWiz-VQA Benchmark Summary ===")
    print(f"Samples evaluated        : {summary.total}")
    print(f"Strict VizWiz accuracy   : {summary.vqa_accuracy * 100:.2f}%")
    print(f"Relaxed accuracy         : {summary.relaxed_accuracy * 100:.2f}%")
    print(f"Zero-Vision offload rate : {summary.ocr_zero_vision_rate * 100:.2f}%")
    print(f"Blurry/unans refusal rate: {summary.unanswerable_refusal_rate * 100:.2f}%")
    print(f"Answerable false refusal : {summary.answerable_false_refusal_rate * 100:.2f}%")
    print(
        f"Latency (ms)             : mean={summary.mean_latency_ms:.0f} "
        f"p50={summary.p50_latency_ms:.0f} p95={summary.p95_latency_ms:.0f}"
    )
    print(f"Route mix                : {summary.route_counts}")

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary.__dict__, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
