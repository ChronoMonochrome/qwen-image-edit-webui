from __future__ import annotations

import base64
import io
import re

import requests
from PIL import Image, ImageOps

from .config import VISION_API_URL, VISION_API_KEY, VISION_API_MODEL, VISION_API_TIMEOUT


def describe_image_with_vision(pil_img: Image.Image, user_instruction: str = "") -> str:
    """Готовит промпт для Qwen-Image-Edit по изображению и инструкции пользователя."""
    if not VISION_API_URL:
        raise RuntimeError("Не задан VISION_API_URL в .env (нужен полный URL /v1/chat/completions).")
    if not VISION_API_MODEL:
        raise RuntimeError("Не задан VISION_API_MODEL в .env (имя модели на OpenAI-compatible сервере).")
    image = ImageOps.exif_transpose(pil_img).convert("RGB")
    max_side = 1536
    if max(image.size) > max_side:
        scale = max_side / float(max(image.size))
        image = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=90, optimize=True)
    image_b64 = base64.b64encode(buffer.getvalue()).decode("ascii")
    system_prompt = (
        "You are an expert prompt writer for Qwen-Image-Edit. Inspect the supplied image and "
        "write a precise, self-contained visual description suitable to be used as the descriptive "
        "part of a Qwen-Image-Edit prompt. Describe only what is visibly present: main subject(s), "
        "their appearance, pose, clothing, objects, environment, background, composition, camera "
        "view, lighting, colors, and visual style. Preserve important spatial relationships and "
        "specific details. Follow the user's instruction if one is provided: it may request a "
        "change to the image, in which case incorporate that change into the final editing prompt "
        "while preserving all unmentioned visual details. If no change is requested, describe the "
        "image faithfully without introducing edits. Do not invent unrelated details, do not mention "
        "uncertainty, and do not add analysis, headings, labels, quotation marks, markdown, or "
        "explanations. Return ONLY the final prompt text in natural English, ready to paste into "
        "Qwen-Image-Edit."
    )
    payload = {
        "model": VISION_API_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": [
                {"type": "text", "text": (user_instruction or "").strip() or "Опиши это изображение как промпт для Qwen-Image-Edit."},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
            ]},
        ],
        "temperature": 0.2,
    }
    headers = {"Content-Type": "application/json"}
    if VISION_API_KEY:
        headers["Authorization"] = f"Bearer {VISION_API_KEY}"
    response = requests.post(VISION_API_URL, headers=headers, json=payload, timeout=VISION_API_TIMEOUT)
    try:
        response.raise_for_status()
    except requests.HTTPError as exc:
        raise RuntimeError(f"Vision API вернул HTTP {response.status_code}: {response.text[:1500]}") from exc
    data = response.json()
    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"Неожиданный формат ответа OpenAI-compatible API: {str(data)[:1000]}") from exc
    if isinstance(content, list):
        content = "\n".join(part.get("text", "") for part in content if isinstance(part, dict) and part.get("text"))
    result = re.sub(r"^```(?:text|markdown)?\s*|\s*```$", "", str(content or "").strip(), flags=re.IGNORECASE).strip()
    if not result:
        raise RuntimeError("Vision-модель вернула пустой промпт.")
    return result
