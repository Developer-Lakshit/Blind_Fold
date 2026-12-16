# Offline Visual Assistant

An **offline-first AI visual accessibility assistant** for blind and low-vision users, built to run locally on **6–8 GB RAM Snapdragon smartphones** (`arm64-v8a`) with a companion Python desktop prototype and evaluation suite.

---

## Core Capabilities

### 1. Android App (`android/`)
Designed for hands-free accessibility with tactile controls, hardware button triggers, directional haptics, and zero cloud dependency:

- **Dual-Lens Camera System (`WideCameraSelector.kt`)**
  - **`READ (1x)` Mode:** Uses the main `1x` autofocus lens (with optional CameraX `ExtensionMode.AUTO` ISP enhancement) and a center reticle for medicine bottles, expiry/manufacturing dates, prices, and fine print.
  - **`NAVIGATE (Wide)` Mode:** Automatically selects the `0.6x` ultrawide lens (`CONTROL_ZOOM_RATIO_RANGE` or widest physical sensor) at full `4:3` sensor aspect ratio.
- **Real-Time Walk Guard (`WalkGuardDetector.kt` + `DepthHazardDetector.kt` + `WalkGuardFramePool.kt`)**
  - **Zero-Allocation Parallel Pipeline:** Reuses pre-allocated upright bitmaps (`<=448 px` for object detection, `256×256` for depth) and executes **EfficientDet-Lite2** (MediaPipe GPU / CPU fallback) concurrently with quantized **MiDaS-V2 `w8a8`** (LiteRT 4-thread CPU XNNPACK).
  - **Object Identification + Path Guidance:** Filters detections to verified pedestrian/obstacle classes (`person`, vehicles, `chair`, `couch`, `Table`, `bench`, `Plant`, `dog`, bags) cross-checked against 3D MiDaS bounding-box depth, then speaks actionable guidance such as:
    - `"Chair ahead, go left"` / `"Person on right, keep center"`
    - `"Stop, dead end"` / `"Dead end ahead, turn around"`
    - `"Wall ahead, go left"` / `"Bear right"` / `"Path clear ahead"`
  - **Resource & Safety Guards:** Dark/covered-camera suppression, thermal and power-saver adaptive frame pacing, directional haptic patterns + urgent tone chirp, and `keepScreenOn` while Walk Guard is active.
- **Hybrid VQA & OCR Pipeline (`IntentRouter.kt` + `OcrProcessor.kt` + `Gemma4LiteRtEngine.kt`)**
  - **Route A (OCR + Regex):** Instant on-device **ML Kit Text Recognition v2** with anchor-based `LabelZoom` and dot-matrix date/price parsing.
  - **Route B (OCR → Text LLM):** Sends recognized text to **Gemma 4 E2B** (`litertlm-android`) without invoking the vision encoder.
  - **Route C (Vision QA):** Runs **Gemma 4 E2B** multimodal inference on GPU (OpenCL + MTP speculative decoding) with automatic CPU fallback.
- **Hands-Free Controls**
  - `Volume Down` / **Tap to Ask:** Ask a spoken question (or interrupt active TTS).
  - `Volume Up`: Toggle `READ (1x)` ↔ `NAVIGATE (Wide)`.
  - Direct voice commands: `"Navigation mode"`, `"Read mode"`, `"Turn on walk guard"`, `"Stop walk guard"`.

### 2. Python Prototype & Evaluation (`main.py`, `eval/`, `train/`)
Desktop OpenCV + `llama-server` (`SmolVLM2-2.2B`) + `whisper.cpp` + Piper TTS prototype along with VizWiz / SANPO evaluation scripts and QLoRA fine-tuning utilities.

---

## Repository Structure

```text
.
├── android/                        # Android Studio Kotlin app (Phase 2, primary)
│   ├── app/src/main/
│   │   ├── assets/                 # Bundled efficientdet_lite2.tflite & midas_w8a8.tflite
│   │   └── java/com/accessibility/visualassistant/
│   │       ├── MainActivity.kt     # CameraX dual-lens, parallel Walk Guard, VQA turn loop
│   │       ├── audio/              # AndroidVoiceEngine (offline STT + TTS)
│   │       ├── routing/            # IntentRouter (word-boundary query + command routing)
│   │       ├── service/            # AssistantForegroundService
│   │       ├── vision/             # WalkGuardDetector, DepthHazardDetector, OcrProcessor, FramePool
│   │       └── vlm/                # Gemma4LiteRtEngine (LiteRT-LM GPU/CPU)
│   ├── scripts/                    # Model download & adb push helper
│   └── README.md                   # Detailed Android build & model setup guide
├── audio/                          # Desktop STT (whisper.cpp) & TTS (Piper) wrappers
├── vision/                         # Desktop OpenCV frame processor
├── vlm/                            # Desktop SmolVLM2 llama-server client
├── eval/                           # VizWiz & SANPO evaluation benchmarks
├── train/                          # QLoRA fine-tuning scripts
├── tests/                          # Python unit tests
├── main.py                         # Desktop CLI entry point
├── config.py                       # Desktop configuration
└── requirements.txt                # Python dependencies
```

---

## Quick Start

### Android App
See [android/README.md](android/README.md) for full instructions. Summary:

1. Open `android/` in **Android Studio** and let Gradle sync (`efficientdet_lite2.tflite` and `midas_w8a8.tflite` are already bundled in `android/app/src/main/assets/`).
2. Connect an `arm64-v8a` Android device (Android 8.0+ / API 26+, 6–8 GB RAM recommended) and click **Run (`▶`)**.
3. For full Gemma 4 E2B VQA/OCR reasoning, download and push `gemma-4-E2B-it.litertlm`:
   ```bash
   export HF_TOKEN=hf_your_token_here
   ./android/scripts/download_and_push_models.sh
   ```

### Python Desktop Prototype & Tests

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run unit tests
python3 -m unittest discover -s tests -v

# Dry-run typed mode (no mic/llama-server needed)
python3 main.py --vlm mock --stt typed --tts print
```

---

## Tech Stack
- **Android:** Kotlin, CameraX `1.4.0`, MediaPipe Tasks Vision `0.10.26` (`EfficientDet-Lite2`), Google AI Edge LiteRT (`MiDaS-V2 w8a8`), LiteRT-LM (`Gemma 4 E2B`), ML Kit Text Recognition `16.0.1`, Android `SpeechRecognizer` & `TextToSpeech`.
- **Desktop Prototype:** Python, OpenCV, `llama.cpp`, `whisper.cpp`, Piper TTS.
