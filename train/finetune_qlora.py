"""4-bit QLoRA fine-tuning script for VizWiz-VQA + synthetic blur robustness.

Designed for 8 GB VRAM GPUs (e.g., RTX 5050):
- Uses NF4 4-bit quantization + LoRA (r=16) + gradient checkpointing.
- Mixes clean VizWiz-VQA train samples with synthetic motion-blur / low-light
  degradations labeled 'unanswerable' so the model learns calibrated refusal.
- Optional --merge exports merged weights for GGUF / LiteRT-LM conversion.
"""

from __future__ import annotations

import argparse
from collections import Counter
import io
from pathlib import Path
import random

import cv2
import numpy as np
from PIL import Image


def apply_synthetic_degradation(pil_img: Image.Image, rng: random.Random) -> tuple[Image.Image, bool]:
    """Randomly apply severe motion blur or darkness; returns (image, severely_degraded)."""
    arr = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
    roll = rng.random()
    if roll < 0.12:
        # Severe motion blur -> unanswerable calibration sample
        k = rng.choice([17, 21, 25])
        kernel = np.zeros((k, k), dtype=np.float32)
        kernel[k // 2, :] = 1.0 / k
        blurred = cv2.filter2D(arr, -1, kernel)
        return Image.fromarray(cv2.cvtColor(blurred, cv2.COLOR_BGR2RGB)), True
    if roll < 0.20:
        # Mild blur -> should still answer accurately
        blurred = cv2.GaussianBlur(arr, (5, 5), 1.2)
        return Image.fromarray(cv2.cvtColor(blurred, cv2.COLOR_BGR2RGB)), False
    return pil_img.convert("RGB"), False


def majority_vizwiz_answer(raw_answers: object) -> str:
    if isinstance(raw_answers, str):
        return raw_answers.strip()
    vals: list[str] = []
    for item in raw_answers or []:
        txt = item.get("answer", "") if isinstance(item, dict) else str(item)
        txt = str(txt).strip()
        if txt:
            vals.append(txt)
    if not vals:
        return "unanswerable"
    return Counter(vals).most_common(1)[0][0]


def load_training_samples(limit: int, seed: int) -> list[dict[str, object]]:
    from datasets import load_dataset

    rng = random.Random(seed)
    attempts = [
        ("lmms-lab-encoder/VizWiz-VQA", "train", None),
        ("lmms-lab-encoder/VizWiz-VQA", "val", None),
        ("Multimodal-Fatima/VizWiz", "train", "refs/convert/parquet"),
    ]
    ds = None
    for ds_id, split_name, rev in attempts:
        try:
            kwargs = {"split": split_name, "streaming": True}
            if rev is not None:
                kwargs["revision"] = rev
            ds = load_dataset(ds_id, **kwargs)
            print(f"Loaded stream: {ds_id} ({split_name})")
            break
        except Exception:
            continue
    if ds is None:
        raise RuntimeError("Could not stream VizWiz training split.")

    samples: list[dict[str, object]] = []
    for idx, row in enumerate(ds):
        if idx >= limit:
            break
        raw_img = row["image"]
        if isinstance(raw_img, Image.Image):
            pil_img = raw_img
        elif isinstance(raw_img, dict) and raw_img.get("bytes") is not None:
            pil_img = Image.open(io.BytesIO(raw_img["bytes"]))
        else:
            continue

        pil_img = pil_img.convert("RGB")
        pil_img.thumbnail((512, 512))
        aug_img, is_unreadable = apply_synthetic_degradation(pil_img, rng)
        answer = "unanswerable" if is_unreadable else majority_vizwiz_answer(row.get("answers") or row.get("answer"))
        samples.append(
            {
                "image": aug_img,
                "question": str(row["question"]).strip(),
                "answer": answer,
            }
        )
    return samples


def main() -> None:
    parser = argparse.ArgumentParser(description="4-bit QLoRA fine-tuning on VizWiz-VQA.")
    parser.add_argument("--model-id", default="HuggingFaceTB/SmolVLM2-2.2B-Instruct")
    parser.add_argument("--train-samples", type=int, default=1500)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "checkpoints")
    parser.add_argument("--merge", action="store_true", help="Merge LoRA adapter into full checkpoint after training")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    try:
        import torch
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import (
            AutoModelForImageTextToText,
            AutoProcessor,
            BitsAndBytesConfig,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:
        raise ImportError(
            "Install training deps first: pip install peft bitsandbytes accelerate"
        ) from exc

    samples = load_training_samples(args.train_samples, args.seed)
    print(f"Prepared {len(samples)} VizWiz training examples.")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    processor = AutoProcessor.from_pretrained(args.model_id)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_id,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model = prepare_model_for_kbit_training(model)

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    def collate_fn(batch: list[dict[str, object]]) -> dict[str, torch.Tensor]:
        texts = []
        images = []
        for ex in batch:
            msgs = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": f"{ex['question']}\nAnswer in 1-4 words or 'unanswerable'."},
                    ],
                },
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": str(ex["answer"])}],
                },
            ]
            texts.append(processor.apply_chat_template(msgs, add_generation_prompt=False))
            images.append([ex["image"]])

        encoded = processor(text=texts, images=images, return_tensors="pt", padding=True)
        labels = encoded["input_ids"].clone()
        labels[labels == processor.tokenizer.pad_token_id] = -100
        encoded["labels"] = labels
        return encoded

    train_args = TrainingArguments(
        output_dir=str(args.output_dir),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=16,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        bf16=True,
        logging_steps=10,
        save_steps=100,
        remove_unused_columns=False,
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=samples,
        data_collator=collate_fn,
    )
    trainer.train()
    model.save_pretrained(str(args.output_dir / "lora_adapter"))
    processor.save_pretrained(str(args.output_dir / "lora_adapter"))
    print(f"Saved LoRA adapter to {args.output_dir / 'lora_adapter'}")

    if args.merge:
        merged_dir = args.output_dir / "merged"
        merged = model.merge_and_unload()
        merged.save_pretrained(str(merged_dir))
        processor.save_pretrained(str(merged_dir))
        print(f"Exported merged model to {merged_dir}")


if __name__ == "__main__":
    main()
