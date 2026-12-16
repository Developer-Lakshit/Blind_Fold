"""Download a lightweight VizWiz-VQA validation subset via Hugging Face Parquet streaming.

Saves N samples (default 250) into eval/data/vizwiz/val/ and eval/data/vizwiz/val.json
so eval_vizwiz.py runs without downloading the full multi-GB dataset archive.
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path


def _open_sample_image(raw_image):
    from PIL import Image

    if isinstance(raw_image, Image.Image):
        return raw_image
    if isinstance(raw_image, dict) and raw_image.get("bytes") is not None:
        return Image.open(io.BytesIO(raw_image["bytes"]))
    if isinstance(raw_image, dict) and raw_image.get("path"):
        return Image.open(raw_image["path"])
    raise TypeError(f"Unsupported image sample type: {type(raw_image)}")


def _load_vizwiz_stream(dataset_id: str):
    from datasets import load_dataset

    attempts = [
        (dataset_id, "val", None),
        (dataset_id, "validation", None),
        ("Multimodal-Fatima/VizWiz", "validation", "refs/convert/parquet"),
    ]
    last_err: Exception | None = None
    for ds_name, split_name, rev in attempts:
        try:
            kwargs = {"split": split_name, "streaming": True}
            if rev is not None:
                kwargs["revision"] = rev
            print(f"Trying {ds_name} (split={split_name}, revision={rev or 'main'})...")
            return load_dataset(ds_name, **kwargs)
        except Exception as exc:  # noqa: BLE001
            last_err = exc
    raise RuntimeError(f"Failed to stream VizWiz dataset: {last_err}") from last_err


def main() -> None:
    parser = argparse.ArgumentParser(description="Download a VizWiz-VQA validation subset.")
    parser.add_argument("--limit", type=int, default=250, help="Number of samples to fetch")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "vizwiz",
        help="Destination directory (default: eval/data/vizwiz)",
    )
    parser.add_argument(
        "--dataset",
        default="lmms-lab-encoder/VizWiz-VQA",
        help="Parquet-backed Hugging Face dataset ID",
    )
    args = parser.parse_args()

    images_dir = args.out_dir / "val"
    images_dir.mkdir(parents=True, exist_ok=True)

    ds = _load_vizwiz_stream(args.dataset)

    records: list[dict[str, object]] = []
    for idx, sample in enumerate(ds):
        if idx >= args.limit:
            break

        img = _open_sample_image(sample["image"])
        filename = sample.get("filename") or f"vizwiz_val_{idx:05d}.jpg"
        out_img = images_dir / Path(str(filename)).name
        img.convert("RGB").save(out_img, format="JPEG", quality=92)

        raw_answers = sample.get("answers") or sample.get("answer") or []
        if isinstance(raw_answers, str):
            raw_answers = [raw_answers]
        norm_answers = [
            a if isinstance(a, dict) else {"answer": str(a)}
            for a in raw_answers
        ]
        answerable = sample.get("answerable")
        if answerable is None:
            unans_votes = sum(
                1 for a in norm_answers if str(a.get("answer", "")).strip().lower() == "unanswerable"
            )
            answerable = 0 if unans_votes >= 5 else 1

        records.append(
            {
                "image": out_img.name,
                "question": str(sample["question"]),
                "answers": norm_answers,
                "answerable": int(answerable),
            }
        )
        if (idx + 1) % 50 == 0:
            print(f"Saved {idx + 1}/{args.limit}...")

    val_json = args.out_dir / "val.json"
    val_json.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"Done! Saved {len(records)} samples to {val_json} and {images_dir}")


if __name__ == "__main__":
    main()
