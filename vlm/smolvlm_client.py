"""VLM client supporting llama.cpp server, Hugging Face Transformers, and mock mode.

Supports both multimodal (image + text) and Route B text-only inference
(so OCR tasks never invoke the vision encoder), strips Gemma 4 thinking tags,
and fits 8 GB GPUs (e.g., RTX 5050) cleanly.
"""

from __future__ import annotations

from dataclasses import dataclass
import io
import json
import re
import time
import urllib.error
import urllib.request

from config import VLMConfig
from vision.frame_processor import ProcessedFrame


@dataclass(frozen=True)
class VLMResponse:
    """Structured VLM output with latency and token accounting."""

    text: str
    latency_ms: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


def strip_thinking_tags(text: str) -> str:
    """Strip Gemma 4 (<|channel>thought...<channel|>) and generic <think> blocks."""
    cleaned = re.sub(r"<\|channel>thought[\s\S]*?<channel\|>", "", text)
    cleaned = re.sub(r"<\|think\|>[\s\S]*?<\|/think\|>", "", cleaned)
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", cleaned)
    return cleaned.strip()


def build_openai_payload(
    frame: ProcessedFrame | None,
    question: str,
    config: VLMConfig,
) -> dict[str, object]:
    """Build an OpenAI-compatible chat completion payload (multimodal or text-only)."""
    if frame is None:
        user_content: object = question
    else:
        user_content = [
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{frame.base64_jpeg}"},
            },
            {"type": "text", "text": question},
        ]

    return {
        "model": config.model_id,
        "temperature": config.temperature,
        "max_tokens": config.max_tokens,
        "messages": [
            {"role": "system", "content": config.system_prompt},
            {"role": "user", "content": user_content},
        ],
    }


class SmolVLMClient:
    """Runs single-turn multimodal (Route C) or text-only (Route B) inference."""

    def __init__(self, config: VLMConfig) -> None:
        self.config = config
        self._hf_processor = None
        self._hf_model = None

    def infer(self, frame: ProcessedFrame, question: str) -> VLMResponse:
        """Run multimodal Vision + Text inference (Route C)."""
        return self._run(frame=frame, question=question)

    def infer_text_only(self, question: str) -> VLMResponse:
        """Run Text-Only inference without invoking the vision encoder (Route B)."""
        return self._run(frame=None, question=question)

    def _run(self, frame: ProcessedFrame | None, question: str) -> VLMResponse:
        clean_q = question.strip()
        if not clean_q:
            raise ValueError("Question must not be empty.")

        start = time.perf_counter()
        backend = self.config.backend
        if backend == "llama_server":
            text, p_tok, c_tok = self._infer_llama_server(frame, clean_q)
        elif backend == "transformers":
            text, p_tok, c_tok = self._infer_transformers(frame, clean_q)
        elif backend == "mock":
            tag = "text_only" if frame is None else frame.mode.value
            text = f"[Mock {tag}] Answering: {clean_q}"
            p_tok, c_tok = 64, 10
        else:
            raise ValueError(f"Unsupported VLM backend: {backend}")

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return VLMResponse(
            text=strip_thinking_tags(text),
            latency_ms=elapsed_ms,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
        )

    def _infer_llama_server(
        self, frame: ProcessedFrame | None, question: str
    ) -> tuple[str, int | None, int | None]:
        payload = build_openai_payload(frame, question, self.config)
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.config.server_url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(
                req, timeout=self.config.timeout_seconds
            ) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise ConnectionError(
                f"Could not reach llama-server at {self.config.server_url}. "
                "Start llama-server with GGUF + mmproj first."
            ) from exc

        choices = data.get("choices", [])
        if not choices:
            raise RuntimeError(f"Unexpected llama-server response: {data}")

        content = choices[0]["message"]["content"]
        usage = data.get("usage", {})
        return (
            str(content),
            usage.get("prompt_tokens"),
            usage.get("completion_tokens"),
        )

    def _ensure_hf_loaded(self) -> None:
        if self._hf_processor is not None and self._hf_model is not None:
            return

        try:
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor
        except ImportError as exc:
            raise ImportError(
                "transformers, torch, and pillow are required for the 'transformers' backend."
            ) from exc

        use_cuda = torch.cuda.is_available()
        dtype = torch.bfloat16 if use_cuda else torch.float32
        self._hf_processor = AutoProcessor.from_pretrained(self.config.model_id)

        load_kwargs: dict[str, object] = {"dtype": dtype}
        # Larger models (e.g. Gemma 4 E2B at ~10 GB BF16) exceed 8 GB GPUs without 4-bit or CPU offload
        if use_cuda and "gemma-4" in self.config.model_id.lower():
            try:
                from transformers import BitsAndBytesConfig

                load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True)
                load_kwargs["device_map"] = "auto"
            except Exception:
                load_kwargs["device_map"] = "auto"

        self._hf_model = AutoModelForImageTextToText.from_pretrained(
            self.config.model_id,
            **load_kwargs,
        )
        if use_cuda and "device_map" not in load_kwargs:
            self._hf_model = self._hf_model.to("cuda")

    def _infer_transformers(
        self, frame: ProcessedFrame | None, question: str
    ) -> tuple[str, int | None, int | None]:
        from PIL import Image
        import torch

        self._ensure_hf_loaded()
        assert self._hf_processor is not None and self._hf_model is not None

        user_items: list[dict[str, object]] = []
        if frame is not None:
            pil_image = Image.open(io.BytesIO(frame.jpeg_bytes)).convert("RGB")
            user_items.append({"type": "image", "image": pil_image})
        user_items.append({"type": "text", "text": question})

        messages = [
            {
                "role": "system",
                "content": [{"type": "text", "text": self.config.system_prompt}],
            },
            {
                "role": "user",
                "content": user_items,
            },
        ]
        template_kwargs: dict[str, object] = {
            "add_generation_prompt": True,
            "tokenize": True,
            "return_dict": True,
            "return_tensors": "pt",
        }
        if "gemma-4" in self.config.model_id.lower():
            template_kwargs["enable_thinking"] = False

        try:
            inputs = self._hf_processor.apply_chat_template(messages, **template_kwargs)
        except TypeError:
            template_kwargs.pop("enable_thinking", None)
            inputs = self._hf_processor.apply_chat_template(messages, **template_kwargs)

        model_device = next(self._hf_model.parameters()).device
        inputs = {k: v.to(model_device) for k, v in inputs.items()}

        prompt_len = int(inputs["input_ids"].shape[-1])
        with torch.inference_mode():
            out_ids = self._hf_model.generate(
                **inputs,
                max_new_tokens=self.config.max_tokens,
                do_sample=self.config.temperature > 0.0,
                temperature=self.config.temperature if self.config.temperature > 0.0 else None,
            )

        gen_ids = out_ids[:, prompt_len:]
        text = self._hf_processor.batch_decode(gen_ids, skip_special_tokens=True)[0]
        return text, prompt_len, int(gen_ids.shape[-1])
