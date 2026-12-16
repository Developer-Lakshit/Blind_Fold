# Offline Visual Assistant — Android App

Android Studio Kotlin application designed for **visually impaired users**, tuned for **Snapdragon 7s Gen 2 (8 GB RAM)** and **6 GB mid-range `arm64-v8a`** devices.

## Architecture Overview

1. **Offline Voice I/O (`AndroidVoiceEngine.kt`)**
   - Uses Android's on-device `SpeechRecognizer` (`EXTRA_PREFER_OFFLINE = true`) and native `TextToSpeech` (`USAGE_ASSISTANCE_ACCESSIBILITY`) with interrupt-safe utterance handling.
2. **Dual-Lens CameraX Setup (`WideCameraSelector.kt`)**
   - **`READ (1x)`:** Main autofocus camera (with optional `ExtensionMode.AUTO` AI-ISP clarity) and center reticle for close-up labels.
   - **`NAVIGATE (Wide)`:** `0.6x` ultrawide camera at full `4:3` sensor aspect ratio.
3. **Real-Time Walk Guard (`WalkGuardDetector.kt` + `DepthHazardDetector.kt` + `WalkGuardFramePool.kt`)**
   - Zero-allocation reusable frame buffers (`objectBitmap` + `256×256` `depthBitmap256`).
   - Concurrent execution of **EfficientDet-Lite2** (`efficientdet_lite2.tflite`, GPU OpenGL ES with CPU fallback) and **MiDaS-V2 `w8a8`** (`midas_w8a8.tflite`, LiteRT 4-thread CPU XNNPACK).
   - Combines high-precision object detection (3D box-depth verified) with monocular path guidance (`"Chair ahead, go left"`, `"Dead end ahead, turn around"`, `"Bear right"`, `"Path clear ahead"`), directional haptics, urgent radar chirps, dark/covered gating, and thermal-aware pacing.
4. **Hybrid VQA & OCR (`IntentRouter.kt` + `OcrProcessor.kt` + `Gemma4LiteRtEngine.kt`)**
   - **Route A:** ML Kit Text Recognition v2 + `LabelZoom` + dot-matrix expiry/price regex.
   - **Route B:** ML Kit OCR → **Gemma 4 E2B** (Text-only).
   - **Route C:** Cropped/scene JPEG → **Gemma 4 E2B** (Vision + Text, GPU OpenCL + MTP speculative decoding with CPU fallback).

## Setup & Deploy

1. `efficientdet_lite2.tflite` and `midas_w8a8.tflite` are bundled in `app/src/main/assets/` so **Walk Guard works immediately offline**.
2. Open `android/` in **Android Studio**, run **Sync Project with Gradle Files**, and click **Run (`▶`)** on your phone.
3. To enable **Gemma 4 E2B** scene Q&A and complex label reading, accept the license for `litert-community/gemma-4-E2B-it-litert-lm` on Hugging Face and push the model to the device:
   ```bash
   export HF_TOKEN=hf_your_token_here
   ./scripts/download_and_push_models.sh
   ```
4. Reopen **Offline Visual Assistant** on your phone.
