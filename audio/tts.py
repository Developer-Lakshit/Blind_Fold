"""Offline Text-to-Speech using Piper TTS + aplay."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import tempfile

from config import AudioConfig


class TextToSpeech:
    """Synthesizes short spoken responses offline."""

    def __init__(self, config: AudioConfig) -> None:
        self.config = config
        self._piper_voice = None

    def speak(self, text: str) -> None:
        """Speak text aloud using the configured offline TTS backend."""
        clean = text.strip()
        if not clean:
            return

        backend = self.config.tts_backend
        if backend == "print":
            print(f"[TTS] {clean}")
            return
        if backend == "piper_cli":
            self._speak_piper_cli(clean)
            return
        if backend == "piper_py":
            self._speak_piper_py(clean)
            return
        raise ValueError(f"Unsupported TTS backend: {backend}")

    def _speak_piper_cli(self, text: str) -> None:
        piper_bin = shutil.which(self.config.piper_bin)
        aplay_bin = shutil.which("aplay")
        if not piper_bin:
            raise FileNotFoundError(
                f"Piper binary '{self.config.piper_bin}' not found in PATH."
            )
        if not aplay_bin:
            raise FileNotFoundError("aplay not found in PATH.")
        if not self.config.piper_model_path.exists():
            raise FileNotFoundError(
                f"Piper ONNX model not found at {self.config.piper_model_path}. "
                "Run scripts/download_models.sh first."
            )

        with tempfile.TemporaryDirectory() as tmp_dir:
            wav_path = Path(tmp_dir) / "reply.wav"
            subprocess.run(
                [
                    piper_bin,
                    "--model",
                    str(self.config.piper_model_path),
                    "--output_file",
                    str(wav_path),
                ],
                input=text,
                text=True,
                check=True,
            )
            subprocess.run([aplay_bin, "-q", str(wav_path)], check=True)

    def _speak_piper_py(self, text: str) -> None:
        try:
            from piper_tts.voice import PiperVoice
        except ImportError:
            try:
                from piper.voice import PiperVoice
            except ImportError as exc:
                raise ImportError(
                    "piper-tts Python package is not installed. Run: pip install piper-tts"
                ) from exc

        aplay_bin = shutil.which("aplay")
        if not aplay_bin:
            raise FileNotFoundError("aplay not found in PATH.")
        if not self.config.piper_model_path.exists():
            raise FileNotFoundError(
                f"Piper ONNX model not found at {self.config.piper_model_path}."
            )

        if self._piper_voice is None:
            self._piper_voice = PiperVoice.load(str(self.config.piper_model_path))

        with tempfile.TemporaryDirectory() as tmp_dir:
            wav_path = Path(tmp_dir) / "reply.wav"
            import wave

            with wave.open(str(wav_path), "wb") as wav_file:
                if hasattr(self._piper_voice, "synthesize_wav"):
                    self._piper_voice.synthesize_wav(text, wav_file)
                else:
                    self._piper_voice.synthesize(text, wav_file)
            subprocess.run([aplay_bin, "-q", str(wav_path)], check=True)
