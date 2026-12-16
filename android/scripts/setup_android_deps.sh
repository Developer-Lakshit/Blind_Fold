#!/usr/bin/env bash
set -euo pipefail

ANDROID_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
THIRD_PARTY_DIR="${ANDROID_DIR}/third_party"
LIBS_DIR="${ANDROID_DIR}/app/libs"
mkdir -p "${THIRD_PARTY_DIR}" "${LIBS_DIR}"

if [ ! -d "${THIRD_PARTY_DIR}/llama.cpp" ]; then
  echo "Cloning llama.cpp into ${THIRD_PARTY_DIR}/llama.cpp..."
  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "${THIRD_PARTY_DIR}/llama.cpp"
else
  echo "llama.cpp already present at ${THIRD_PARTY_DIR}/llama.cpp"
fi

echo ""
echo "Next steps:"
echo "1. Download the latest sherpa-onnx Android AAR into ${LIBS_DIR}/"
echo "   (from https://github.com/k2fsa/sherpa-onnx/releases)"
echo "2. Open ${ANDROID_DIR} in Android Studio and build for arm64-v8a."
