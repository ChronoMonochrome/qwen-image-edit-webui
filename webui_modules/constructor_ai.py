
from __future__ import annotations

import base64
import copy
import io
import json
import logging
import re

import gradio as gr
import requests
from PIL import Image, ImageOps

from .config import (
    VISION_API_URL,
    VISION_API_KEY,
    VISION_API_MODEL,
    VISION_API_TIMEOUT,
    GROQ_API_URL,
    GROQ_API_KEY,
    GROQ_API_MODEL,
)
from .constructor_state import normalize_state

logger = logging.getLogger(__name__)


# ============================================================
# PROVIDERS
# ============================================================

def _provider_config(provider: str) -> tuple[str, str, str]:
    provider = (provider or "local").strip().lower()

    if provider == "groq":
        if not GROQ_API_KEY:
            raise RuntimeError("Не задан GROQ_API_KEY в .env")

        if not GROQ_API_URL:
            raise RuntimeError("Не задан GROQ_API_URL в .env")

        if not GROQ_API_MODEL:
            raise RuntimeError("Не задан GROQ_API_MODEL в .env")

        return GROQ_API_URL, GROQ_API_KEY, GROQ_API_MODEL

    if provider != "local":
        raise RuntimeError(f"Неизвестный AI-провайдер: {provider}")

    if not VISION_API_URL:
        raise RuntimeError("Не задан VISION_API_URL в .env")

    if not VISION_API_MODEL:
        raise RuntimeError("Не задан VISION_API_MODEL в .env")

    return VISION_API_URL, VISION_API_KEY, VISION_API_MODEL


def _api_headers(api_key: str) -> dict:
    headers = {
        "Content-Type": "application/json",
    }

    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    return headers


def _chat_completion(
    messages: list[dict],
    provider: str = "local",
    temperature: float = 0.2,
) -> str:
    api_url, api_key, model = _provider_config(provider)

    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
    }

    response = requests.post(
        api_url,
        headers=_api_headers(api_key),
        json=payload,
        timeout=VISION_API_TIMEOUT,
    )

    try:
        response.raise_for_status()
    except requests.HTTPError as exc:
        body = response.text[:2000]
        raise RuntimeError(
            f"Ошибка API ({response.status_code}): {body}"
        ) from exc

    return _extract_message_content(response.json())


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


# ============================================================
# STABLE DIFFUSION WEIGHT TAGS
# ============================================================

_WEIGHT_PATTERN = re.compile(
    r"\(\s*([^():]+?)\s*:\s*([+-]?\d+(?:\.\d+)?)\s*\)"
)


def _extract_weighted_terms(
    prompt: str,
) -> tuple[str, list[tuple[str, float]]]:
    """
    Извлекает конструкции вида:
        (term:1.2)
        (term two:1.7)

    Возвращает исходный текст без весовых конструкций
    и список терминов с числовыми весами.
    """

    weighted_terms: list[tuple[str, float]] = []

    def replace(match: re.Match) -> str:
        term = match.group(1).strip()

        try:
            weight = float(match.group(2))
        except ValueError:
            return match.group(0)

        if term:
            weighted_terms.append((term, weight))

        return term

    cleaned_prompt = _WEIGHT_PATTERN.sub(
        replace,
        prompt or "",
    )

    cleaned_prompt = re.sub(
        r"[ \t]{2,}",
        " ",
        cleaned_prompt,
    )

    cleaned_prompt = re.sub(
        r" *\n *",
        "\n",
        cleaned_prompt,
    ).strip()

    return cleaned_prompt, weighted_terms


def _format_weight_instructions(
    weighted_terms: list[tuple[str, float]],
) -> str:
    if not weighted_terms:
        return ""

    sorted_terms = sorted(
        weighted_terms,
        key=lambda item: item[1],
        reverse=True,
    )

    lines = []

    for term, weight in sorted_terms:
        lines.append(
            f"- {term!r}: relative emphasis weight {weight:g}"
        )

    return (
        "\n\nRELATIVE EMPHASIS INSTRUCTIONS:\n"
        "The source prompt contains Stable Diffusion-style "
        "weighted terms. Their numeric weights define relative "
        "visual importance and MUST be translated into natural "
        "language emphasis.\n"
        "A higher weight means noticeably stronger emphasis. "
        "A lower weight means less emphasis, while the term "
        "must still be preserved.\n"
        "Compare all weights against each other, not in isolation. "
        "For example, 1.7 must receive clearly stronger emphasis "
        "than 1.3, and 1.3 stronger emphasis than 1.2.\n"
        "Use natural wording such as 'prominent', 'strong emphasis', "
        "'clearly visible', 'noticeable', or 'subtle'. Do not output "
        "the numeric weights or Stable Diffusion syntax.\n"
        "Preserve every weighted term and its relative priority.\n\n"
        "Weighted terms:\n"
        + "\n".join(lines)
    )


def _validate_rewritten_prompt(result: str) -> str:
    result = (result or "").strip()

    if not result:
        raise RuntimeError("AI вернул пустой промпт.")

    if _WEIGHT_PATTERN.search(result):
        raise RuntimeError(
            "AI вернул промпт с необработанными весовыми тегами. "
            "Попробуйте повторить обработку."
        )

    return result


# ============================================================
# TEXT PROMPT REFINEMENT
# ============================================================

def refine_prompt_with_ai(
    prompt: str,
    provider: str = "local",
) -> str:
    cleaned_prompt, weighted_terms = _extract_weighted_terms(prompt)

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
- Preserve the relative importance of weighted terms.
- Convert all weighted terms into natural-language emphasis.
- Never output Stable Diffusion weight syntax such as (term:1.2).
- Return ONLY the final prompt.
- No headings, explanations or markdown.
"""

    user_content = cleaned_prompt

    user_content += _format_weight_instructions(weighted_terms)

    result = _chat_completion(
        messages=[
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": user_content,
            },
        ],
        provider=provider,
        temperature=0.2,
    )

    return _validate_rewritten_prompt(result)


# ============================================================
# IMAGE ENCODING
# ============================================================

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


# ============================================================
# IMAGE-BASED PROMPT REWRITING
# ============================================================

def rewrite_prompt_with_image(
    image: Image.Image | None,
    prompt: str = "",
    block_name: str = "visual details",
    provider: str = "local",
) -> str:
    """
    Переписывает промпт с учётом изображения.

    Если prompt заполнен:
        Использует его как исходную инструкцию и сохраняет
        смысл, уточняя детали по изображению.

    Если prompt пуст:
        Самостоятельно формирует промпт на основе изображения
        и названия части конструктора.

    Весовые теги Stable Diffusion преобразуются
    в естественный язык с сохранением относительного акцента.
    """

    if image is None:
        raise gr.Error("Не передано изображение для анализа.")

    cleaned_prompt, weighted_terms = _extract_weighted_terms(
        prompt or ""
    )

    block_name = (block_name or "visual details").strip()

    system_prompt = """
You are an expert visual analyst and prompt engineer
specializing in Qwen-Image-Edit.

You receive:
1. An image.
2. A component name describing which part of an image-editing
   prompt is being written.
3. Optionally, an existing prompt that must be improved.

Your task is to produce one detailed, self-contained
English prompt for the requested component.

VISUAL GROUNDING:
- Carefully inspect the supplied image.
- Use visible evidence as the primary source of visual details.
- Do not invent details that cannot be reasonably inferred.
- Focus on the component category specified by the user.
- Preserve relevant details from the image.

WHEN AN EXISTING PROMPT IS PROVIDED:
- Treat it as the user's intended direction.
- Preserve its meaning and requested details.
- Improve clarity, specificity and natural wording.
- Use the image to clarify and enrich the description.
- Do not replace the user's intent with an unrelated description.
- If the prompt conflicts with visible image details, preserve
  the requested editing intent while describing the image
  accurately.

WHEN NO EXISTING PROMPT IS PROVIDED:
- Create a useful description of the requested component
  based on the image.
- Make the result suitable for direct use in Qwen-Image-Edit.
- Do not mention that the prompt was generated automatically.

STABLE DIFFUSION WEIGHTS:
- Weighted terms are supplied separately in the user message.
- Preserve every weighted term.
- Translate relative weights into natural-language emphasis.
- A higher weight must receive noticeably stronger emphasis.
- Do not output numeric weights or syntax such as (term:1.2).

OUTPUT:
- Write natural, fluent English.
- Use a coherent prompt, not a list of analysis notes.
- Return ONLY the final prompt.
- No headings, explanations, markdown or commentary.
"""

    user_text = (
        f"Component category: {block_name}\n\n"
    )

    if cleaned_prompt:
        user_text += (
            "Existing prompt to improve:\n"
            f"{cleaned_prompt}\n\n"
            "Improve this prompt using the supplied image. "
            "Preserve the user's intended meaning and details."
        )
    else:
        user_text += (
            "No existing prompt was supplied. "
            "Create a new, useful prompt describing the visible "
            "details relevant to this component."
        )

    user_text += _format_weight_instructions(weighted_terms)

    try:
        result = _chat_completion(
            messages=[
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
                                "url": _image_to_jpeg_data_url(image),
                            },
                        },
                    ],
                },
            ],
            provider=provider,
            temperature=0.2,
        )

        return _validate_rewritten_prompt(result)

    except Exception as exc:
        logger.exception("Image-based prompt rewriting failed")

        raise gr.Error(
            f"Ошибка переписывания промпта через AI: {exc}"
        ) from exc


# ============================================================
# JSON PARSING
# ============================================================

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


# ============================================================
# DESCRIBE ONE PRESET IMAGE
# ============================================================

def describe_preset_image(
    image: Image.Image | None,
    block_name: str,
    current_prompt: str = "",
    use_current_prompt: bool = False,
    provider: str = "local",
    source_image: Image.Image | None = None,
) -> str:
    """
    Анализирует изображение одного блока.

    Если образец блока отсутствует, использует исходное
    изображение конструктора.
    """

    # Приоритет: образец блока, затем исходное изображение.
    if image is None:
        image = source_image

    if image is None:
        raise gr.Error(
            "Не загружено ни образцовое, ни исходное изображение."
        )

    block_name = (block_name or "visual details").strip()

    system_prompt = """
You are an expert visual analyst and prompt writer for Qwen-Image-Edit.

Inspect the supplied image and write a precise English description
suitable for one component of an image-editing prompt.

Rules:
- Describe only details visibly supported by the image.
- Focus on the requested component category.
- Use concise but informative natural English.
- Preserve important visible details.
- Do not invent invisible or uncertain details.
- Do not mention that you are analyzing an image.
- Return only the description, without headings or explanations.
"""

    user_text = (
        f"Component category: {block_name}\n\n"
        "Describe the visible information relevant to this component."
    )

    if use_current_prompt and (current_prompt or "").strip():
        user_text += (
            "\n\nAdditional user instruction and context:\n"
            f"{current_prompt.strip()}\n\n"
            "Use this text as guidance for the description. "
            "Improve and update it using the visual evidence. "
            "Do not merely repeat it if the image shows more "
            "specific or useful details."
        )

    try:
        result = _chat_completion(
            messages=[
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
                                "url": _image_to_jpeg_data_url(image),
                            },
                        },
                    ],
                },
            ],
            provider=provider,
            temperature=0.2,
        )

        if not result:
            raise RuntimeError("AI вернул пустое описание.")

        return result.strip()

    except Exception as exc:
        logger.exception("Preset image description failed")

        raise gr.Error(
            f"Ошибка описания изображения через AI: {exc}"
        ) from exc



# ============================================================
# DESCRIBE SOURCE IMAGE INTO ALL BLOCKS
# ============================================================

def describe_image_into_empty_blocks(
    source_image: Image.Image | None,
    builder_state: dict,
    provider: str = "local",
) -> dict:
    """
    Анализирует исходное изображение через выбранный API
    и полностью перезаполняет все части конструктора.
    """

    if source_image is None:
        raise gr.Error(
            "Сначала загрузите исходное изображение."
        )

    state = copy.deepcopy(normalize_state(builder_state))

    text_parts = []

    for block in state["blocks"]:
        text_parts.append({
            "id": block["id"],
            "name": block["name"],
        })

    system_prompt = """
You are an expert visual analyst and prompt writer for Qwen-Image-Edit.

You receive:
1. One source image.
2. A JSON list describing independent prompt components.

Generate a NEW description for EVERY component.

Important rules:
- Always generate descriptions for ALL supplied components.
- Ignore any previously entered descriptions.
- Replace existing text with your new analysis.
- Describe only details visibly supported by the image.
- Use precise visual language.
- Write every description in natural English.
- Preserve important visible details.
- Do not invent invisible or uncertain details.
- Each component must describe only information relevant to its category.
- Do not leave any component empty if it can be described from the image.

Return ONLY valid JSON in exactly this structure:

{
  "blocks": {
    "EXACT_BLOCK_ID": "English description"
  }
}

Important:
- Use every exact block ID supplied in the input.
- Include ALL supplied block IDs.
- No markdown.
- No explanations.
- No additional JSON fields.
"""

    user_text = (
        "Analyze the source image and generate fresh descriptions "
        "for EVERY prompt component.\n\n"
        + json.dumps(
            {"parts": text_parts},
            ensure_ascii=False,
            indent=2,
        )
    )

    try:
        content = _chat_completion(
            messages=[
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
                                "url": _image_to_jpeg_data_url(source_image),
                            },
                        },
                    ],
                },
            ],
            provider=provider,
            temperature=0.2,
        )

        ai_blocks = _parse_ai_blocks(content)

    except Exception as exc:
        logger.exception("AI image description failed")

        raise gr.Error(
            f"Ошибка анализа изображения через AI: {exc}"
        ) from exc

    missing_ids = []

    for block in state["blocks"]:
        block_id = block["id"]
        description = ai_blocks.get(block_id)

        if isinstance(description, str) and description.strip():
            block["prompt"] = description.strip()
        else:
            missing_ids.append(block_id)

    if missing_ids:
        logger.warning(
            "AI не вернул описания для частей: %s",
            ", ".join(missing_ids),
        )

    return state
