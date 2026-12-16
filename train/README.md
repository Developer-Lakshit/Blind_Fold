# 4-Bit QLoRA Fine-Tuning (8 GB RTX 5050)

Fine-tune `SmolVLM2-2.2B-Instruct` or `google/gemma-4-E2B-it` on **VizWiz-VQA + synthetic motion-blur/low-light augmentations**.

## 1. Install Training Packages
```bash
source .venv/bin/activate
pip install peft bitsandbytes accelerate
```

## 2. Run QLoRA Training
```bash
python3 train/finetune_qlora.py \
  --model-id HuggingFaceTB/SmolVLM2-2.2B-Instruct \
  --train-samples 1500 \
  --max-steps 200 \
  --merge
```
*(Swap `--model-id google/gemma-4-E2B-it` if targeting Android Gemma 4 E2B; then convert the merged checkpoint to `.litertlm` via `ai-edge-torch` before pushing to Android.)*

## 3. Re-Evaluate Merged Model
```bash
python3 eval/eval_vizwiz.py \
  --limit 250 \
  --vlm transformers \
  --model-id train/checkpoints/merged \
  --out-json eval/vizwiz_report_finetuned.json
```
