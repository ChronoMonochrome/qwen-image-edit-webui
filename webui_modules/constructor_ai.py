from __future__ import annotations
import copy
import base64, io, json, logging, re
import gradio as gr
import requests
from PIL import Image, ImageOps
from .config import VISION_API_URL, VISION_API_KEY, VISION_API_MODEL, VISION_API_TIMEOUT
from .constructor_state import normalize_state
logger = logging.getLogger(__name__)

def _api_headers() -> dict:
    headers = {
        "Content-Type": "application/json",
    }

    if VISION_API_KEY:
        headers["Authorization"] = f"Bearer {VISION_API_KEY}"

    return headers


def _check_vision_config() -> None:
    if not VISION_API_URL:
        raise RuntimeError(
            "Не задан VISION_API_URL в .env"
        )

    if not VISION_API_MODEL:
        raise RuntimeError(
            "Не задан VISION_API_MODEL в .env"
        )


def _extract_message_content(data: dict) -> str:
    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(
            f"Неожиданный формат ответа API: {str(data)[:1000]}"
        ) from exc

    if isinstance(content, list):
        content = "\n".join(
            item.get("text", "")
            for item in content
            if isinstance(item, dict)
        )

    result = str(content or "").strip()

    result = re.sub(
        r"^```(?:json|text|markdown)?\s*|\s*```$",
        "",
        result,
        flags=re.IGNORECASE,
    ).strip()

    return result


def refine_prompt_with_ai(prompt: str) -> str:
    _check_vision_config()

    system_prompt = """
You are an expert prompt engineer for Qwen-Image-Edit.

You receive a prompt assembled from independent visual components:
appearance, clothing, pose, camera and other visual properties.

Combine all supplied components into one coherent,
detailed, self-contained English image editing prompt.

Rules:
- Preserve every requested visual detail.
- Do not omit any requested component.
- Resolve contradictions only when necessary.
- Do not invent unrelated visual details.
- Keep the prompt suitable for Qwen-Image-Edit.
- Return ONLY the final prompt.
- No headings, explanations or markdown.
"""

    payload = {
        "model": VISION_API_MODEL,
        "messages": [
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
        "temperature": 0.2,
    }

    response = requests.post(
        VISION_API_URL,
        headers=_api_headers(),
        json=payload,
        timeout=VISION_API_TIMEOUT,
    )

    response.raise_for_status()

    result = _extract_message_content(response.json())

    if not result:
        raise RuntimeError("AI вернул пустой промпт.")

    return result


def _image_to_jpeg_data_url(image: Image.Image) -> str:
    image = ImageOps.exif_transpose(image).convert("RGB")

    max_side = 1536

    if max(image.size) > max_side:
        scale = max_side / float(max(image.size))

        image = image.resize(
            (
                max(1, round(image.width * scale)),
                max(1, round(image.height * scale)),
            ),
            Image.Resampling.LANCZOS,
        )

    buffer = io.BytesIO()

    image.save(
        buffer,
        format="JPEG",
        quality=90,
        optimize=True,
    )

    encoded = base64.b64encode(
        buffer.getvalue()
    ).decode("ascii")

    return f"data:image/jpeg;base64,{encoded}"


def _parse_ai_blocks(content: str) -> dict:
    """
    Ожидается:
    {
        "blocks": {
            "block_id_1": "description",
            "block_id_2": "description"
        }
    }
    """

    content = content.strip()

    content = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        content,
        flags=re.IGNORECASE,
    ).strip()

    start = content.find("{")
    end = content.rfind("}")

    if start < 0 or end <= start:
        raise RuntimeError(
            "AI не вернул JSON с описаниями частей."
        )

    data = json.loads(content[start:end + 1])

    if not isinstance(data, dict):
        raise RuntimeError("Некорректный JSON от AI.")

    blocks = data.get("blocks", data)

    if not isinstance(blocks, dict):
        raise RuntimeError(
            "Поле blocks должно быть JSON-объектом."
        )

    return blocks


def describe_image_into_empty_blocks(
    source_image: Image.Image | None,
    builder_state: dict,
) -> dict:
    """
    Анализирует исходное изображение через Vision API.

    Передаются:
    - исходное изображение;
    - названия частей;
    - тексты существующих частей.

    Изображения пресетов не передаются.

    AI заполняет только пустые текстовые поля.
    """

    if source_image is None:
        raise gr.Error("Сначала загрузите исходное изображение.")

    _check_vision_config()

    state = copy.deepcopy(normalize_state(builder_state))

    # Передаем только текстовую структуру.
    text_parts = []

    empty_ids = set()

    for block in state["blocks"]:
        current_prompt = (block["prompt"] or "").strip()

        text_parts.append({
            "id": block["id"],
            "name": block["name"],
            "current_text": current_prompt,
            "is_empty": not bool(current_prompt),
        })

        if not current_prompt:
            empty_ids.add(block["id"])

    if not empty_ids:
        raise gr.Error(
            "Все части уже заполнены. Нет пустых полей."
        )

    system_prompt = """
You are an expert visual analyst and prompt writer for Qwen-Image-Edit.

You receive:
1. One source image.
2. A JSON list describing independent prompt components.

Your task is to inspect the image and produce descriptions
for the EMPTY components only.

For every empty component:
- Describe only visible details relevant to that component.
- Use precise visual language.
- Write the description in natural English.
- Preserve important details.
- Do not invent invisible details.
- Do not include information belonging to unrelated components.

For components that already contain text:
- Do not rewrite them.
- Do not modify them.
- Do not return replacements for them.

Return ONLY valid JSON in exactly this structure:

{
  "blocks": {
    "EXACT_BLOCK_ID": "English description"
  }
}

Important:
- Use the exact block IDs supplied in the input.
- Include only empty blocks.
- No markdown.
- No explanations.
- No additional JSON fields.
"""

    user_text = (
        "Analyze this image and fill the empty prompt components.\n\n"
        "The following data contains TEXT ONLY. "
        "No preset reference images are included.\n\n"
        + json.dumps(
            {"parts": text_parts},
            ensure_ascii=False,
            indent=2,
        )
    )

    payload = {
        "model": VISION_API_MODEL,
        "messages": [
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": user_text,
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": _image_to_jpeg_data_url(
                                source_image
                            ),
                        },
                    },
                ],
            },
        ],
        "temperature": 0.2,
    }

    try:
        response = requests.post(
            VISION_API_URL,
            headers=_api_headers(),
            json=payload,
            timeout=VISION_API_TIMEOUT,
        )

        response.raise_for_status()

        content = _extract_message_content(
            response.json()
        )

        ai_blocks = _parse_ai_blocks(content)

    except Exception as exc:
        logger.exception("AI image description failed")

        raise gr.Error(
            f"Ошибка анализа изображения через AI: {exc}"
        ) from exc

    # Обновляем только пустые поля.
    for block in state["blocks"]:
        block_id = block["id"]

        if block_id not in empty_ids:
            continue

        description = ai_blocks.get(block_id)

        if isinstance(description, str) and description.strip():
            block["prompt"] = description.strip()

    return state
