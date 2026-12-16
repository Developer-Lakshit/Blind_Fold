#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS_DIR="${ROOT_DIR}/models"
mkdir -p "${MODELS_DIR}"

echo "Downloading Whisper tiny.en (q5_1) for offline STT..."
curl -L --fail -o "${MODELS_DIR}/ggml-tiny.en-q5_1.bin" \
  "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny.en-q5_1.bin"

echo "Downloading Piper en_US-lessac-medium ONNX + config for offline TTS..."
curl -L --fail -o "${MODELS_DIR}/en_US-lessac-medium.onnx" \
  "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx"
curl -L --fail -o "${MODELS_DIR}/en_US-lessac-medium.onnx.json" \
  "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json"

echo ""
echo "Models downloaded to ${MODELS_DIR}."
echo "For SmolVLM2-2.2B-Instruct GGUF, start llama-server directly with:"
echo "  llama-server -hf ggml-org/SmolVLM2-2.2B-Instruct-GGUF:Q4_K_M -c 512 --port 8080"
