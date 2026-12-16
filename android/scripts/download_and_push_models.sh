#!/usr/bin/env bash
set -euo pipefail

LOCAL_DIR="${HOME}/android-models"
ADB_BIN="${ADB:-${HOME}/Android/Sdk/platform-tools/adb}"
PKG="com.accessibility.visualassistant"
MODEL_NAME="gemma-4-E2B-it.litertlm"
MODEL_PATH="${LOCAL_DIR}/${MODEL_NAME}"
DEST_EXT="/sdcard/Android/data/${PKG}/files/models"

mkdir -p "${LOCAL_DIR}"

if [ ! -f "${MODEL_PATH}" ]; then
  echo "Downloading ${MODEL_NAME} from Hugging Face (litert-community/gemma-4-E2B-it-litert-lm)..."
  echo "Note: Gemma models require accepting the license on Hugging Face and setting HF_TOKEN."
  if [ -n "${HF_TOKEN:-}" ]; then
    curl -L --fail -C - -H "Authorization: Bearer ${HF_TOKEN}" \
      -o "${MODEL_PATH}" \
      "https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm/resolve/main/${MODEL_NAME}"
  else
    echo "ERROR: ${MODEL_PATH} not found and HF_TOKEN is not set."
    echo "Export HF_TOKEN=hf_... (or place ${MODEL_NAME} in ${LOCAL_DIR}/) and re-run."
    exit 1
  fi
fi

echo "Pushing ${MODEL_NAME} to Android device..."
"${ADB_BIN}" shell "mkdir -p ${DEST_EXT}"
"${ADB_BIN}" push "${MODEL_PATH}" "${DEST_EXT}/"
"${ADB_BIN}" shell "run-as ${PKG} mkdir -p files/models"
"${ADB_BIN}" shell "tar -cf - -C ${DEST_EXT} ${MODEL_NAME} | run-as ${PKG} tar -xf - -C files/models"
"${ADB_BIN}" shell "run-as ${PKG} ls -lh files/models"
