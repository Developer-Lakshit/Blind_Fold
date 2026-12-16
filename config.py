"""Configuration for the Phase 1 Offline Visual Assistant prototype.

Defaults are tuned to mirror Phase 2 Android constraints (6-8 GB RAM,
Snapdragon 7s Gen 2): 448x448 image budget, single-turn n_ctx=512,
short spoken answers (max_tokens=32), and Q4_0/Q4_K_M GGUF weights.
"""

from dataclasses import dataclass, field
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"


READ_TEXT_KEYWORDS: tuple[str, ...] = (
    "read",
    "expiration",
    "expiry",
    "expire",
    "date",
    "label",
    "text",
    "say",
    "written",
    "bottle",
    "medicine",
    "price",
    "sign",
    "number",
)


@dataclass(frozen=True)
class VisionConfig:
    """OpenCV capture and edge-resolution tuning parameters."""

    camera_index: int = 0
    capture_width: int = 1280
    capture_height: int = 720
    target_size: int = 448
    jpeg_quality: int = 85


@dataclass(frozen=True)
class VLMConfig:
    """SmolVLM2-2.2B-Instruct inference settings."""

    backend: str = "llama_server"  # "llama_server" | "transformers" | "mock"
    server_url: str = "http://127.0.0.1:8080/v1/chat/completions"
    model_id: str = "HuggingFaceTB/SmolVLM2-2.2B-Instruct"
    n_ctx: int = 512
    max_tokens: int = 32
    temperature: float = 0.1
    timeout_seconds: float = 30.0
    system_prompt: str = (
        "You are an offline visual assistant for a blind or visually impaired user. "
        "Answer in one short, direct spoken sentence (under 18 words). "
        "Prioritize immediate hazards, obstacles, or exact text requested. "
        "If text is unreadable or uncertain, say so plainly."
    )


@dataclass(frozen=True)
class AudioConfig:
    """Offline STT (Whisper) and TTS (Piper) settings."""

    stt_backend: str = "whisper_cli"  # "whisper_cli" | "faster_whisper" | "typed"
    whisper_bin: str = "whisper-cli"
    whisper_model_path: Path = MODELS_DIR / "ggml-tiny.en-q5_1.bin"
    whisper_threads: int = 4
    sample_rate: int = 16000
    record_seconds: float = 4.0

    tts_backend: str = "piper_cli"  # "piper_cli" | "piper_py" | "print"
    piper_bin: str = "piper"
    piper_model_path: Path = MODELS_DIR / "en_US-lessac-medium.onnx"


@dataclass(frozen=True)
class AppConfig:
    """Top-level application configuration."""

    vision: VisionConfig = field(default_factory=VisionConfig)
    vlm: VLMConfig = field(default_factory=VLMConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
