"""Offline Speech-to-Text using whisper.cpp CLI, faster-whisper, or typed input."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import tempfile
import wave

import numpy as np

from config import AudioConfig


class SpeechToText:
    """Records short voice prompts and transcribes them offline."""

    def __init__(self, config: AudioConfig) -> None:
        self.config = config
        self._faster_model = None

    def record_wav(self, wav_path: Path) -> Path:
        """Record 16 kHz mono PCM WAV audio using arecord."""
        arecord = shutil.which("arecord")
        if not arecord:
            raise RuntimeError("arecord not found. Install alsa-utils or use --stt typed.")

        duration = max(1, int(round(self.config.record_seconds)))
        cmd = [
            arecord,
            "-q",
            "-f",
            "S16_LE",
            "-r",
            str(self.config.sample_rate),
            "-c",
            "1",
            "-d",
            str(duration),
            str(wav_path),
        ]
        subprocess.run(cmd, check=True)
        return wav_path

    def transcribe_wav(self, wav_path: Path) -> str:
        """Transcribe a 16 kHz WAV file using the configured offline STT backend."""
        backend = self.config.stt_backend
        if backend == "whisper_cli":
            return self._transcribe_whisper_cli(wav_path)
        if backend == "faster_whisper":
            return self._transcribe_faster_whisper(wav_path)
        raise ValueError(f"Unsupported STT backend for audio file: {backend}")

    def listen_and_transcribe(self) -> str:
        """Capture a voice question (or prompt for typed text in typed mode)."""
        if self.config.stt_backend == "typed":
            return input("Ask a question (or 'q' to quit): ").strip()

        with tempfile.TemporaryDirectory() as tmp_dir:
            wav_path = Path(tmp_dir) / "query.wav"
            self.record_wav(wav_path)
            return self.transcribe_wav(wav_path)

    def _transcribe_whisper_cli(self, wav_path: Path) -> str:
        whisper_bin = shutil.which(self.config.whisper_bin) or self.config.whisper_bin
        if not Path(whisper_bin).exists() and not shutil.which(self.config.whisper_bin):
            raise FileNotFoundError(
                f"whisper.cpp binary '{self.config.whisper_bin}' not found in PATH."
            )
        if not self.config.whisper_model_path.exists():
            raise FileNotFoundError(
                f"Whisper model not found at {self.config.whisper_model_path}. "
                "Run scripts/download_models.sh first."
            )

        cmd = [
            str(whisper_bin),
            "-m",
            str(self.config.whisper_model_path),
            "-f",
            str(wav_path),
            "-t",
            str(self.config.whisper_threads),
            "-nt",  # no timestamps
            "-np",  # no extra prints
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return " ".join(result.stdout.strip().split())

    def _transcribe_faster_whisper(self, wav_path: Path) -> str:
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise ImportError(
                "faster-whisper is not installed. Run: pip install faster-whisper"
            ) from exc

        if self._faster_model is None:
            self._faster_model = WhisperModel(
                "tiny.en",
                device="cpu",
                compute_type="int8",
                cpu_threads=self.config.whisper_threads,
            )

        audio_f32 = _load_wav_float32(wav_path)
        segments, _ = self._faster_model.transcribe(audio_f32, beam_size=1)
        return " ".join(seg.text.strip() for seg in segments).strip()


def _load_wav_float32(wav_path: Path) -> np.ndarray:
    """Read a 16-bit PCM WAV file into a mono float32 array in [-1.0, 1.0]."""
    with wave.open(str(wav_path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())
    if sampwidth != 2:
        raise ValueError(f"Expected 16-bit PCM WAV, got sample width {sampwidth} bytes.")
    pcm = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        pcm = pcm.reshape(-1, channels).mean(axis=1)
    return pcm
