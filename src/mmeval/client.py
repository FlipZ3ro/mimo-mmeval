"""Vision-capable MiMo client wrapping the OpenAI SDK."""

from __future__ import annotations

import base64
import io
import os
from dataclasses import dataclass

from openai import OpenAI
from PIL import Image
from tenacity import retry, stop_after_attempt, wait_exponential


@dataclass
class VLMReply:
    content: str
    usage: dict[str, int]


def pil_to_data_url(img: Image.Image, max_side: int = 1280) -> str:
    img = img.convert("RGB")
    w, h = img.size
    if max(w, h) > max_side:
        scale = max_side / max(w, h)
        img = img.resize((int(w * scale), int(h * scale)))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode()
    return f"data:image/jpeg;base64,{b64}"


class MMClient:
    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
    ) -> None:
        self.api_key = api_key or os.environ.get("MIMO_API_KEY")
        if not self.api_key:
            raise RuntimeError("MIMO_API_KEY missing — see .env.example")
        self.base_url = base_url or os.environ.get(
            "MIMO_BASE_URL", "https://token-plan-sgp.xiaomimimo.com/v1"
        )
        self.model = model or os.environ.get("MIMO_VISION_MODEL", "mimo-v2-omni")
        self._client = OpenAI(api_key=self.api_key, base_url=self.base_url)

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=15))
    def ask(self, image: Image.Image, question: str, *, max_tokens: int = 512) -> VLMReply:
        url = pil_to_data_url(image)
        r = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": question},
                        {"type": "image_url", "image_url": {"url": url}},
                    ],
                }
            ],
            max_tokens=max_tokens,
            temperature=0,
        )
        u = r.usage
        return VLMReply(
            content=(r.choices[0].message.content or "").strip(),
            usage={
                "prompt_tokens": u.prompt_tokens,
                "completion_tokens": u.completion_tokens,
                "total_tokens": u.total_tokens,
            },
        )
