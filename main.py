"""Phase 1 Offline Visual Assistant (OpenCV + Whisper + SmolVLM2-2.2B + Piper).

Run with:
  python3 main.py --vlm llama_server --stt whisper_cli --tts piper_cli
Or for quick keyboard/dry-run testing without audio/server:
  python3 main.py --vlm mock --stt typed --tts print
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import select
import sys
import threading
import time

import cv2

from audio import SpeechToText, TextToSpeech
from config import AppConfig
from vision import FrameMode, FrameProcessor, select_frame_mode
from vlm import SmolVLMClient


@dataclass(frozen=True)
class TurnMetrics:
    """Per-stage latency measurements for one assistant turn."""

    stt_ms: float
    vision_ms: float
    vlm_ms: float
    tts_ms: float
    total_ms: float
    frame_mode: FrameMode

    def format_summary(self) -> str:
        return (
            f"[Latency] mode={self.frame_mode.value} | "
            f"STT={self.stt_ms:.0f}ms | Vision={self.vision_ms:.0f}ms | "
            f"VLM={self.vlm_ms:.0f}ms | TTS={self.tts_ms:.0f}ms | "
            f"TOTAL={self.total_ms:.0f}ms"
        )


def run_single_turn(
    question: str,
    raw_frame_bgr,
    processor: FrameProcessor,
    vlm: SmolVLMClient,
    tts: TextToSpeech,
    stt_ms: float = 0.0,
) -> tuple[str, TurnMetrics]:
    """Execute one Vision -> VLM -> TTS turn and return the answer + latency metrics."""
    turn_start = time.perf_counter()

    v_start = time.perf_counter()
    mode = select_frame_mode(question)
    processed = processor.preprocess(raw_frame_bgr, mode)
    vision_ms = (time.perf_counter() - v_start) * 1000.0

    vlm_resp = vlm.infer(processed, question)

    t_start = time.perf_counter()
    tts.speak(vlm_resp.text)
    tts_ms = (time.perf_counter() - t_start) * 1000.0

    total_ms = stt_ms + (time.perf_counter() - turn_start) * 1000.0
    metrics = TurnMetrics(
        stt_ms=stt_ms,
        vision_ms=vision_ms,
        vlm_ms=vlm_resp.latency_ms,
        tts_ms=tts_ms,
        total_ms=total_ms,
        frame_mode=mode,
    )
    return vlm_resp.text, metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 1 Offline Visual Assistant (SmolVLM2-2.2B)"
    )
    parser.add_argument(
        "--vlm",
        choices=["llama_server", "transformers", "mock"],
        default="llama_server",
        help="VLM backend (default: llama_server)",
    )
    parser.add_argument(
        "--stt",
        choices=["whisper_cli", "faster_whisper", "typed"],
        default="whisper_cli",
        help="STT backend (default: whisper_cli)",
    )
    parser.add_argument(
        "--tts",
        choices=["piper_cli", "piper_py", "print"],
        default="piper_cli",
        help="TTS backend (default: piper_cli)",
    )
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index")
    parser.add_argument(
        "--target-size",
        type=int,
        default=448,
        help="Edge image budget (default: 448 for 448x448)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=32,
        help="Maximum VLM output tokens (default: 32)",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Disable OpenCV preview window (useful over SSH)",
    )
    return parser.parse_args()


def run_gui_loop(
    cfg: AppConfig,
    processor: FrameProcessor,
    stt: SpeechToText,
    vlm: SmolVLMClient,
    tts: TextToSpeech,
) -> None:
    """Keep the OpenCV webcam preview live while STT/VLM/TTS run in a worker thread."""
    state_lock = threading.Lock()
    latest_frame = None
    busy = False
    status_text = "SPACE: Ask | Q: Quit"

    def set_status(text: str, is_busy: bool | None = None) -> None:
        nonlocal status_text, busy
        with state_lock:
            status_text = text
            if is_busy is not None:
                busy = is_busy

    def worker() -> None:
        try:
            print("Listening...")
            stt_start = time.perf_counter()
            question = stt.listen_and_transcribe()
            stt_ms = (time.perf_counter() - stt_start) * 1000.0
            if not question:
                print("No speech detected.")
                return

            with state_lock:
                snap = None if latest_frame is None else latest_frame.copy()
            if snap is None:
                return

            set_status("Thinking (SmolVLM2-2.2B)...")
            turn_start = time.perf_counter()
            v_start = time.perf_counter()
            mode = select_frame_mode(question)
            processed = processor.preprocess(snap, mode)
            vision_ms = (time.perf_counter() - v_start) * 1000.0

            vlm_resp = vlm.infer(processed, question)

            set_status("Speaking...")
            t_start = time.perf_counter()
            tts.speak(vlm_resp.text)
            tts_ms = (time.perf_counter() - t_start) * 1000.0

            total_ms = stt_ms + (time.perf_counter() - turn_start) * 1000.0
            metrics = TurnMetrics(
                stt_ms=stt_ms,
                vision_ms=vision_ms,
                vlm_ms=vlm_resp.latency_ms,
                tts_ms=tts_ms,
                total_ms=total_ms,
                frame_mode=mode,
            )
            print(f"Q: {question}\nA: {vlm_resp.text}\n{metrics.format_summary()}\n")
        except Exception as exc:  # noqa: BLE001
            print(f"[Error] {exc}")
        finally:
            set_status("SPACE / ENTER: Ask | Q: Quit", is_busy=False)
            print("Ready! Press [SPACE] in camera window (or [ENTER] here) for next question.")

    print("Press [SPACE] in camera window (or [ENTER] in terminal) to speak, or [q] to quit.")
    while True:
        frame = processor.read_raw_frame()
        with state_lock:
            latest_frame = frame
            current_status = status_text
            is_busy = busy

        preview = frame.copy()
        h, w = preview.shape[:2]
        half = cfg.vision.target_size // 2
        color = (0, 200, 255) if is_busy else (0, 255, 0)
        cv2.rectangle(
            preview,
            (w // 2 - half, h // 2 - half),
            (w // 2 + half, h // 2 + half),
            color,
            2,
        )
        cv2.putText(
            preview,
            current_status,
            (16, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2,
        )
        cv2.imshow("Offline Visual Assistant - Phase 1", preview)

        key = cv2.waitKey(1) & 0xFF
        terminal_trigger = False
        terminal_quit = False
        try:
            if sys.stdin.isatty() and select.select([sys.stdin], [], [], 0)[0]:
                line = sys.stdin.readline().strip().lower()
                if line in {"q", "quit", "exit"}:
                    terminal_quit = True
                else:
                    terminal_trigger = True
        except Exception:  # noqa: BLE001
            pass

        if key == ord("q") or terminal_quit:
            break
        if (key == ord(" ") or terminal_trigger) and not is_busy:
            set_status("Listening...", is_busy=True)
            threading.Thread(target=worker, daemon=True).start()

    cv2.destroyAllWindows()


def main() -> None:
    args = parse_args()
    base = AppConfig()
    cfg = AppConfig(
        vision=replace(base.vision, camera_index=args.camera, target_size=args.target_size),
        vlm=replace(base.vlm, backend=args.vlm, max_tokens=args.max_tokens),
        audio=replace(base.audio, stt_backend=args.stt, tts_backend=args.tts),
    )

    processor = FrameProcessor(cfg.vision)
    stt = SpeechToText(cfg.audio)
    tts = TextToSpeech(cfg.audio)
    vlm = SmolVLMClient(cfg.vlm)

    print("Offline Visual Assistant (Phase 1 - SmolVLM2-2.2B)")
    print(f"VLM={cfg.vlm.backend} | STT={cfg.audio.stt_backend} | TTS={cfg.audio.tts_backend}")

    with processor:
        if args.headless or cfg.audio.stt_backend == "typed":
            while True:
                stt_start = time.perf_counter()
                question = stt.listen_and_transcribe()
                stt_ms = (time.perf_counter() - stt_start) * 1000.0
                if not question or question.lower() in {"q", "quit", "exit"}:
                    break

                frame = processor.read_raw_frame()
                answer, metrics = run_single_turn(
                    question, frame, processor, vlm, tts, stt_ms=stt_ms
                )
                print(f"Q: {question}\nA: {answer}\n{metrics.format_summary()}\n")
            return

        run_gui_loop(cfg, processor, stt, vlm, tts)


if __name__ == "__main__":
    main()
