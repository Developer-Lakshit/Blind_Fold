# Engineering Evaluation & Fine-Tuning Guide (VizWiz-VQA + SANPO)

## 1. Evaluate Hybrid Router on VizWiz-VQA (200–300 Images)
Install optional Python OCR + Hugging Face `datasets` in `.venv`:
```bash
source .venv/bin/activate
pip install rapidocr-onnxruntime datasets
```

Download a 250-image VizWiz validation subset into `eval/data/vizwiz/`:
```bash
python3 eval/download_vizwiz.py --limit 250
```

Run the benchmark:
```bash
python3 eval/eval_vizwiz.py \
  --limit 250 \
  --vlm transformers \
  --model-id HuggingFaceTB/SmolVLM2-2.2B-Instruct \
  --blur-threshold 35.0 \
  --out-json eval/vizwiz_report.json
```

Outputs:
- **VizWiz soft accuracy** (`min(1, matches / 3)`)
- **Blurry / unanswerable refusal rate** vs **false refusal rate**
- **Route distribution** (`route_a_regex`, `route_b_ocr_text`, `route_c_vision`, `refused_blurry`)
- **Mean / p50 / p95 latency (ms)**

## 2. Evaluate Navigation & Hallucinations on SANPO
Prepare a manifest JSON of extracted SANPO frames (`image`, `question`, `hazard`, `direction`, `obstacles`) and run:
```bash
python3 eval/eval_sanpo.py \
  --manifest /path/to/sanpo_eval.json \
  --images-dir /path/to/sanpo_frames \
  --limit 200 \
  --vlm transformers \
  --model-id google/gemma-4-E2B-it
```

Outputs:
- **Hazard recall & precision**
- **Hallucination rate** (obstacles mentioned by the VLM that are absent in ground truth)
- **Direction accuracy** (`left` / `right` / `ahead`)

## 3. Fine-Tuning (QLoRA) Note for Gemma 4 E2B -> Android `.litertlm`
Always run the VizWiz + SANPO evaluation **before** fine-tuning—most accuracy and latency gains come from fixing blur gating, OCR date parsing, and navigation prompts. If fine-tuning is still needed:
1. Run 4-bit QLoRA (`peft` + `bitsandbytes` + `trl`) on your RTX 5050 (8 GB VRAM) using the VizWiz unanswerable/text-reading + SANPO obstacle subsets (`batch_size=1`, `grad_accum=16`, `gradient_checkpointing=True`).
2. Merge the LoRA adapter back into FP16/BF16 weights.
3. Re-export and quantize the merged checkpoint to `.litertlm` using `ai-edge-torch` / `litert-torch` before pushing to Android.
