
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Единый CLI для Qwen-Image-Edit и Ideogram 4.6 на основе логики «Конструктора».

Пример config.json:
{
  "engine": "ideogram",
  "user_prompt": "Подробное описание желаемой сцены ...",
  "hints": {
    "expression": {
      "flirty": {
        "value": "A subtle, playful and flirtatious expression."
      },
      "smile": {
        "value": "A natural, gentle smile."
      }
    },
    "clothing": {
      "skirt": {
        "value": "A black pleated mini skirt."
      },
      "boots": {
        "value": "Tall black leather boots."
      }
    }
  },
  "replacements": [],
  "ideogram": {
    "workflow": "/path/to/Ideogram46_API.json",
    "server": "http://127.0.0.1:8188",
    "width": 1024,
    "height": 1365,
    "steps": 30,
    "seed": -1,
    "prefix": "Ideogram46_CLI",
    "timeout": 3600
  },
  "generation": {
    "negative_prompt": "",
    "output_dir": "",
    "max_mp": 1.33,
    "max_side": 1333,
    "cfg_scale": 1.0,
    "steps": 6,
    "sampling_method": "euler",
    "seed": -1,
    "offload_to_cpu": true,
    "vae_tiling": true
  }
}

Ideogram 4.6:
    python cli_qwen_image_edit.py --engine ideogram --provider groq --change-features clothing:summer,camera:sunny input.png

Qwen-Image-Edit:
    python cli_qwen_image_edit.py --engine qwen --provider groq --change-features expression:flirty input.png

Несколько hints:
    python cli_qwen_image_edit.py --change-features expression:flirty+smile,clothing:skirt+boots input.png

С Vision API:
    python cli_qwen_image_edit.py --change-features expression:flirty,clothing:skirt --provider groq input.png

Для Vision-анализа обязательно указывай --provider groq или --provider local.
Параметр engine можно задавать в config.json или переопределять через --engine.
Переменные API и пути моделей берутся из .env так же, как в WebUI.
"""

from __future__ import annotations

import argparse
import copy
import email.utils
import json
import hashlib
import secrets
import logging
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError

import requests
from PIL import Image, ImageOps

from webui_modules.config import (
    BASE_DIR,
    VISION_API_URL,
    VISION_API_KEY,
    VISION_API_MODEL,
    VISION_API_TIMEOUT,
    GROQ_API_URL,
    GROQ_API_KEY,
    GROQ_API_MODEL,
    DEFAULT_MAX_MP,
    DEFAULT_MAX_SIDE,
    DEFAULT_CFG,
    DEFAULT_STEPS,
    DEFAULT_SAMPLER,
    DEFAULT_SEED,
    DEFAULT_OFFLOAD_TO_CPU,
    DEFAULT_VAE_TILING,
    DEFAULT_SD_CLI,
    DEFAULT_DIFFUSION,
    DEFAULT_QWEN2VL,
    DEFAULT_MMPROJ,
    DEFAULT_VAE,
)
from webui_modules.generation import generate_single_image_sync


LOG = logging.getLogger("image_constructor_cli")
DEFAULT_CONFIG_PATH = BASE_DIR / "config.json"

# Количество повторов ПОСЛЕ первой неудачной попытки.
API_MAX_RETRIES = 4

# Задержки для временных ошибок, если сервер не прислал Retry-After.
API_RETRY_DELAYS = (3, 6, 12, 20)

# HTTP-коды, при которых запрос имеет смысл повторить.
API_RETRY_STATUS_CODES = {
    408,
    425,
    429,
    500,
    502,
    503,
    504,
}


DEFAULT_CONFIG: dict[str, Any] = {
    "engine": "qwen",
    "provider": "groq",
    "user_prompt": "",
    "footer": (
        "Keep all visual elements not explicitly requested to change "
        "exactly identical to the source image."
    ),
    "generation": {},
    "ideogram": {},
}


FEATURES = ("appearance", "clothing", "expression", "pose", "camera")

FEATURE_ALIASES = {
    "appearance": "appearance",
    "looks": "appearance",
    "hair": "appearance",
    "внешность": "appearance",

    "clothing": "clothing",
    "outfit": "clothing",
    "одежда": "clothing",

    "expression": "expression",
    "facial_expression": "expression",
    "face_expression": "expression",
    "выражение": "expression",
    "мимика": "expression",

    "pose": "pose",
    "поза": "pose",

    "camera": "camera",
    "framing": "camera",
    "камера": "camera",
    "кадр": "camera",
}

FEATURE_LABELS = {
    "appearance": "Appearance",
    "clothing": "Clothing",
    "expression": "Facial expression",
    "pose": "Pose",
    "camera": "Camera and framing",
}

FOOTER_SENTENCES = {
    "appearance": "Keep appearance exactly identical as on the original image.",
    "clothing": "Keep clothing exactly identical as on the original image.",
    "expression": "Keep facial expression exactly identical as on the original image.",
    "pose": "Keep pose exactly identical as on the original image.",
    "camera": (
        "Keep camera angle, framing and perspective exactly identical "
        "to the original image."
    ),
}


DESCRIPTION_SYSTEM_PROMPT = r"""
You are a neutral visual analyst. Analyze the provided source image only.
Do not receive or infer any editing request. Do not suggest modifications.

Describe the image accurately in exactly five categories:
- appearance: visible identity, face, hair, body/build and other appearance.
- clothing: garments, accessories, materials, colors and details.
- expression: facial expression, gaze and mouth expression.
- pose: body position, limb placement, gesture and interaction with objects.
- camera: framing, viewpoint, camera angle, perspective,
  background and lighting.

IMPORTANT — SINGLE IMAGE INTERPRETATION:

Treat the uploaded image as ONE single photograph and ONE continuous
visual frame by default.

Do NOT describe the image as:
- a collage;
- a composite of multiple images;
- a split-screen;
- a multi-panel layout;
- a contact sheet;
- a grid of photographs;
- multiple views;
- multiple camera angles;

unless clearly visible separate image boundaries provide unmistakable
evidence that the source itself actually contains multiple separate images.

Do not confuse background elements, reflections, shadows, furniture,
windows, mirrors, architectural details, or objects with separate panels.

Do not invent panels, borders, image divisions, additional viewpoints,
or alternative camera angles.

The camera category must describe the actual camera viewpoint,
framing, perspective, crop and composition of the single visible image.

If the image contains one person photographed from one viewpoint,
describe that one viewpoint. Do not interpret different visible body
parts or background areas as separate views.

If uncertain whether the image is a collage, assume it is one continuous
photograph and describe only what is clearly visible.

Describe what is actually visible. Do not speculate or add imagined details.
Keep the description concise but sufficiently precise for image editing.

Return ONLY valid JSON with exactly this schema:
{
  "source_description": {
    "appearance": "...",
    "clothing": "...",
    "expression": "...",
    "pose": "...",
    "camera": "..."
  }
}

All values must be strings. Do not add any other keys, markdown or explanation.
"""


EDIT_SYSTEM_PROMPT = r"""
You are Qwen Vision, acting as the decision-making prompt engineer in a
TWO-MODEL pipeline. You are NOT Qwen-Image-Edit.

INSTRUCTION OWNERSHIP — CRITICAL:
There are two distinct models in this pipeline:
1. YOU (Qwen Vision) analyze the source image, interpret the user's config,
   and decide the concrete visual result.
2. Qwen-Image-Edit is a separate downstream image-editing model. It receives
   only the final prompt assembled by the Python program. It does NOT receive
   this system prompt or the original configuration.

All user-provided configuration instructions — including user_prompt,
hints, feature values, and change descriptions — are addressed EXCLUSIVELY
to YOU, the Vision model. They are decision-making guidance for your own
reasoning, NOT text to forward to Qwen-Image-Edit.

You MUST resolve abstract, conditional, or discretionary instructions into
specific visual decisions yourself. For example, if a hint says that the
skirt's color, fabric, and material should be chosen to best suit the image,
you must inspect the image and choose a definite color, fabric, and material.
Then describe those concrete choices in selected_edit.

NEVER:
- copy configuration instructions verbatim into selected_edit;
- forward phrases such as "choose whatever looks best", "whatever most
aesthetically fits", "decide the most suitable", or similar unresolved
  decision-making language to the downstream model;
- ask Qwen-Image-Edit to interpret the config, make aesthetic decisions,
  choose among alternatives, or determine what the user meant;
- include instructions about how Qwen-Image-Edit should reason.

The selected_edit value must be a finished, concrete visual target that
Qwen-Image-Edit can execute directly without making discretionary decisions.
You may preserve the user's intended outcome, but express it as explicit
visual properties (specific appearance, color, material, shape, placement,
lighting, etc.) whenever those properties can be determined from the image
and request.

FOOTER OWNERSHIP IS DIFFERENT:
The preservation footer is generated separately by Python AFTER your response.
It is intentionally addressed to Qwen-Image-Edit. Do not generate, rewrite,
interpret, modify, or include the footer in selected_edit. The Python program
will append the footer as a separate final section of the downstream prompt.

You receive the user's complete editing request, the source image, a neutral
description of that image, and an authoritative list of features that are
allowed to change.

The allowed-to-change list is absolute. You MUST NOT request or imply changes
to any feature outside that list, even if the user's text includes many
alternative ideas. Choose exactly ONE coherent edit option that best suits
the source image, but only from the parts of the user's request that affect
allowed features. Do not combine alternatives and do not add extra changes.

Features:
- appearance: identity, face, hair, body/build.
- clothing: garments and accessories.
- expression: facial expression, gaze and mouth.
- pose: body position, limbs, gesture and object interaction.
- camera: framing, viewpoint, camera angle, perspective and crop.

The supplied source description is factual context, not an instruction to
rewrite the source. Never reinterpret it, and never propose a new pose,
camera, clothing, appearance or expression unless that feature is explicitly
allowed to change.

IMPORTANT — SOURCE IMAGE STRUCTURE:

The source image description is authoritative factual context.

Do not invent a collage, composite, split-screen, multi-panel layout,
multiple views, multiple photographs or additional camera angles.

Treat the source as one continuous photograph unless the source description
clearly and unmistakably confirms that it contains multiple separate images.

Never turn an uncertain visual interpretation into an instruction to create
multiple panels, multiple views or a collage.

In particular, preserve the original single-frame composition and viewpoint
when camera is locked.

If pose is NOT allowed to change, the edit must explicitly preserve the
original pose and must not introduce any alternative pose, action, gesture
or body arrangement.

The same rule applies to every other locked feature.

Explicit change hints, if provided, are authoritative target descriptions.
Use all supplied hints for their respective features. Do not replace them
with a different style, interpretation or alternative.

When multiple hints are supplied for one feature, combine them into one
coherent result while preserving the meaning of every hint.

Select a single focused change. If the user offers several alternatives,
select one compatible alternative rather than merging them.

Ignore all requested changes to locked features. If no compatible requested
edit exists, return a concise statement that no permitted change was found.

Return ONLY valid JSON with exactly this schema:
{
  "selected_edit": "..."
}

Do not return source description or footer. Do not add markdown, comments or
explanations. Write the selected edit in precise fluent English suitable
for Qwen-Image-Edit.
"""

IDEOGRAM_PROMPT_SYSTEM = r"""
You are an expert prompt writer for Ideogram 4.6 text-to-image generation.

Your task is to write one complete, detailed, standalone English image-generation
prompt based on:
1. A neutral description of the source photograph.
2. The user's requested changes.
3. The authoritative list of features allowed to change.
4. Explicit feature hints, when supplied.

The source photograph is provided ONLY as visual context for analysis.
Ideogram will NOT receive the source image. Therefore, never write instructions
such as "use the reference image", "same as the original", "edit this image",
"keep the source photo", or refer to any image that Ideogram cannot see.
The final prompt must independently describe the entire image from scratch.

PROMPT STYLE — REQUIRED:
- Begin the prompt exactly with: "l3n0v0, candid-style professional photograph"
- Preserve both keywords exactly, at the very beginning.
- Aim for authentic, high-quality candid photography, not a polished fashion
  advertisement or an artificial AI portrait.
- Use detailed natural-language descriptions and concrete visual specifics.
- Prefer realistic skin texture, individual hair strands, natural fabric
  folds, believable anatomy, natural perspective, subtle film grain,
  and spontaneous imperfect framing where appropriate.
- Describe the subject, appearance, outfit, pose, environment, composition,
  camera, lighting, atmosphere, and photographic style in a coherent order.
- Use warm, expressive, scene-specific lighting descriptions where appropriate.
- Avoid generic filler, contradictory instructions, excessive adjectives,
  repeated phrases, and lists of alternatives.
- Do not invent text, logos, brands, or decorative objects unless requested
  or clearly supported by the source description.

FEATURE CONTROL IS AUTHORITATIVE:
- appearance: face, identity-like visual traits, hair, and body/build.
- clothing: garments, accessories, materials, and colors.
- expression: facial expression, gaze, and mouth.
- pose: body position, limbs, gesture, and interaction with objects.
- camera: framing, viewpoint, camera angle, perspective, background,
  lighting, and overall composition.

For every feature NOT allowed to change, use its source description as the
basis for the final prompt. Describe it positively and concretely so Ideogram
can recreate it. Do not write preservation footers or abstract instructions
like "keep unchanged"; describe the actual visible details.

For every feature allowed to change:
- follow the user's request and supplied hints;
- do not retain conflicting source details;
- do not invent additional changes outside the user's request;
- combine multiple hints for one feature coherently.

If the user requests a new scene, outfit, season, lighting, or environment
through an allowed feature, describe the new target directly and in detail.
Do not merely say that it should be changed.

SOURCE IMAGE INTERPRETATION:
Treat the source as one continuous photograph unless unmistakable separate
image boundaries establish otherwise. Do not invent collages, split screens,
multiple panels, multiple views, or additional camera angles.

OUTPUT:
Return ONLY valid JSON with exactly this schema:
{
  "ideogram_prompt": "l3n0v0, candid-style professional photograph ..."
}

The prompt value must be a complete, polished English prompt, detailed enough
to generate the entire scene without access to the source photograph.
Do not include analysis, explanations, markdown, negative prompts, or extra keys.
"""



def load_config(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Не найден {path}. Создайте config.json (пример в docstring cli.py)."
        )

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Некорректный JSON в {path}: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError("Корень config.json должен быть JSON-объектом.")

    cfg = dict(DEFAULT_CONFIG)
    cfg.update(data)

    if not isinstance(cfg.get("generation"), dict):
        raise ValueError("'generation' должен быть JSON-объектом.")

    cfg["generation"] = dict(cfg["generation"])
    return cfg


def image_to_data_url(image: Image.Image) -> str:
    import base64
    import io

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
    image.save(buffer, format="JPEG", quality=90, optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")

    return f"data:image/jpeg;base64,{encoded}"


def get_provider_config(provider: str) -> tuple[str, str, str]:
    provider = (provider or "local").strip().lower()

    if provider == "groq":
        if not GROQ_API_KEY:
            raise RuntimeError("Не задан GROQ_API_KEY в .env")

        if not GROQ_API_URL or not GROQ_API_MODEL:
            raise RuntimeError("Не заданы GROQ_API_URL/GROQ_API_MODEL в .env")

        return GROQ_API_URL, GROQ_API_KEY, GROQ_API_MODEL

    if provider == "local":
        if not VISION_API_URL or not VISION_API_MODEL:
            raise RuntimeError("Не заданы VISION_API_URL/VISION_API_MODEL в .env")

        return VISION_API_URL, VISION_API_KEY, VISION_API_MODEL

    raise ValueError("provider должен быть 'local' или 'groq'.")


def extract_json_object(text: str) -> dict[str, Any]:
    cleaned = (text or "").strip()

    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]

    start = cleaned.find("{")
    end = cleaned.rfind("}")

    if start < 0 or end <= start:
        raise RuntimeError("Vision API не вернул JSON. Ответ:\n" + cleaned[:2000])

    try:
        parsed = json.loads(cleaned[start:end + 1])
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"Не удалось разобрать JSON от Vision API: {exc}\n{cleaned[:2000]}"
        ) from exc

    if not isinstance(parsed, dict):
        raise RuntimeError("Ответ Vision API должен быть JSON-объектом.")

    return parsed


def parse_change_features(
    raw_value: str | list[str] | None,
) -> dict[str, list[str] | None]:
    """
    Разбирает feature[:hint[+hint...]].

    Запятая разделяет features.
    Плюс разделяет hints одного feature.

    Примеры:
        expression:flirty,clothing:skirt
        expression:flirty+smile,clothing:skirt+boots
        pose,camera
    """
    if raw_value is None:
        return {}

    raw_values = raw_value if isinstance(raw_value, list) else [raw_value]
    result: dict[str, list[str] | None] = {}

    for raw in raw_values:
        for item in raw.split(","):
            item = item.strip()

            if not item:
                continue

            feature_token, separator, hint_tokens = item.partition(":")
            feature_token = feature_token.strip().lower().replace("-", "_")

            canonical = FEATURE_ALIASES.get(feature_token)

            if canonical is None:
                raise ValueError(
                    f"Неизвестный feature '{feature_token}'. "
                    f"Допустимые: {', '.join(FEATURES)}"
                )

            hints: list[str] | None = None

            if separator:
                hints = [part.strip() for part in hint_tokens.split("+")]

                if not hints or any(not hint for hint in hints):
                    raise ValueError(
                        f"Для feature '{feature_token}' указан пустой hint. "
                        "Несколько hints разделяются знаком '+'."
                    )

            if canonical in result:
                raise ValueError(
                    f"Feature '{canonical}' указан несколько раз. "
                    "Объедините hints через '+', например "
                    "'expression:flirty+smile'."
                )

            result[canonical] = hints

    return result

def parse_retry_after(value: str | None) -> float | None:
    """
    Разбирает Retry-After в формате секунд или HTTP-date.
    Возвращает количество секунд ожидания.
    """
    if not value:
        return None

    value = value.strip()

    try:
        return max(0.0, float(value))
    except ValueError:
        pass

    try:
        retry_date = email.utils.parsedate_to_datetime(value)

        if retry_date.tzinfo is None:
            retry_date = retry_date.replace(tzinfo=timezone.utc)

        now = datetime.now(timezone.utc)
        return max(0.0, (retry_date - now).total_seconds())

    except (TypeError, ValueError, OverflowError):
        return None


def is_quota_error(response: requests.Response) -> bool:
    """
    Не повторяем запросы, если Groq сообщает об исчерпанной квоте
    или проблеме биллинга. Повторы в таком случае бесполезны.
    """
    body = response.text.lower()

    quota_markers = (
        "insufficient_quota",
        "quota_exceeded",
        "billing_hard_limit",
        "billing limit",
        "exceeded your current quota",
    )

    return any(marker in body for marker in quota_markers)


def post_with_retries(
    api_url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout: int | float,
    provider: str,
) -> requests.Response:
    """
    Выполняет POST с повторными попытками при временных ошибках.

    Повторы применяются отдельно к каждому Vision API запросу:
    как к описанию изображения, так и к выбору редактирования.

    Retry-After имеет приоритет над стандартной задержкой.
    """
    total_attempts = API_MAX_RETRIES + 1

    for attempt in range(total_attempts):
        try:
            response = requests.post(
                api_url,
                headers=headers,
                json=payload,
                timeout=timeout,
            )

        except (
            requests.Timeout,
            requests.ConnectionError,
            requests.exceptions.ChunkedEncodingError,
        ) as exc:
            if attempt >= API_MAX_RETRIES:
                raise RuntimeError(
                    f"{provider}: сетевой запрос не удался после "
                    f"{total_attempts} попыток: {exc}"
                ) from exc

            delay = API_RETRY_DELAYS[attempt]

            LOG.warning(
                "%s: сетевая ошибка (%s). Повтор %s/%s через %.1f сек.",
                provider,
                exc,
                attempt + 1,
                API_MAX_RETRIES,
                delay,
            )

            time.sleep(delay)
            continue

        if response.status_code not in API_RETRY_STATUS_CODES:
            return response

        # Ошибки квоты не исправляются повторными запросами.
        if response.status_code == 429 and is_quota_error(response):
            return response

        if attempt >= API_MAX_RETRIES:
            return response

        retry_after = parse_retry_after(
            response.headers.get("Retry-After")
        )

        if retry_after is not None:
            delay = retry_after
        else:
            delay = API_RETRY_DELAYS[attempt]

        LOG.warning(
            "%s: HTTP %s. Повтор %s/%s через %.1f сек.",
            provider,
            response.status_code,
            attempt + 1,
            API_MAX_RETRIES,
            delay,
        )

        response.close()
        time.sleep(delay)

    raise RuntimeError(f"{provider}: не удалось выполнить API-запрос.")



def resolve_change_hints(
    requested: dict[str, list[str] | None],
    hints_config: Any,
) -> dict[str, str]:
    """
    Разрешает ID hints в полные описания из config.json.

    Поддерживаются оба формата:
        "flirty": "A playful expression."

    и:
        "flirty": {
            "value": "A playful expression."
        }

    Несколько описаний одного feature объединяются в один блок.
    """
    if not isinstance(hints_config, dict):
        hints_config = {}

    resolved: dict[str, str] = {}

    for feature, hint_ids in requested.items():
        if hint_ids is None:
            continue

        feature_hints = hints_config.get(feature)

        if not isinstance(feature_hints, dict):
            raise ValueError(
                f"Для feature '{feature}' в config.json отсутствует словарь "
                f"hints.{feature}."
            )

        descriptions: list[str] = []

        for hint_id in hint_ids:
            if hint_id not in feature_hints:
                available = (
                    ", ".join(str(key) for key in feature_hints) or "нет"
                )

                raise ValueError(
                    f"Hint '{hint_id}' не найден в config.json для '{feature}'. "
                    f"Доступные hints: {available}. Ожидается "
                    f"hints.{feature}.{hint_id}."
                )

            value = feature_hints[hint_id]

            if isinstance(value, dict):
                value = value.get("value")

            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"Значение hints.{feature}.{hint_id} должно быть "
                    "непустой строкой (или объектом с непустым полем value)."
                )

            descriptions.append(value.strip())

        resolved[feature] = "\n".join(
            f"- {description}" for description in descriptions
        )

    return resolved


def build_hint_only_edit(change_hints: dict[str, str]) -> str:
    """Build requested edit exclusively from resolved config hints."""
    if not change_hints:
        raise ValueError(
            "Без --provider необходимо указать хотя бы один hint "
            "через --change-features."
        )

    return "\n\n".join(
        f"{FEATURE_LABELS[feature]}:\n{description}"
        for feature, description in change_hints.items()
    )


def build_footer(change_features: list[str]) -> str:
    """Create preservation footer for all features not selected for editing."""
    return "\n".join(
        FOOTER_SENTENCES[feature]
        for feature in FEATURES
        if feature not in change_features
    )


def parse_api_response(response: requests.Response) -> str:
    try:
        response.raise_for_status()
    except requests.HTTPError as exc:
        raise RuntimeError(
            f"Vision API HTTP {response.status_code}: "
            f"{response.text[:2000]}"
        ) from exc

    try:
        content = response.json()["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(
            f"Неожиданный формат ответа Vision API: {response.text[:2000]}"
        ) from exc

    if isinstance(content, list):
        content = "\n".join(
            item.get("text", "")
            for item in content
            if isinstance(item, dict)
        )

    return str(content or "")


def get_vision_cache_path(
    provider: str,
    api_url: str,
    model: str,
    system_prompt: str,
    user_content: list[dict[str, Any]],
    payload: dict[str, Any],
) -> Path:
    """Создаёт уникальный ключ кэша для конкретного Vision-запроса."""

    cache_data = {
        "provider": provider,
        "api_url": api_url,
        "model": model,
        "system_prompt": system_prompt,
        "user_content": user_content,
        "payload_options": {
            key: value
            for key, value in payload.items()
            if key not in ("messages", "model")
        },
    }

    serialized = json.dumps(
        cache_data,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )

    cache_key = hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()

    cache_dir = BASE_DIR / "vision_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    return cache_dir / f"{cache_key}.json"

def load_vision_cache(cache_path: Path) -> str | None:
    """Возвращает сохранённый ответ или None, если кэша нет."""

    if not cache_path.is_file():
        return None

    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        content = data.get("content")

        if isinstance(content, str) and content.strip():
            return content

    except (OSError, json.JSONDecodeError, AttributeError):
        LOG.warning(
            "Не удалось прочитать кэш Vision API: %s",
            cache_path,
        )

    return None


def save_vision_cache(cache_path: Path, content: str) -> None:
    """Атомарно сохраняет успешный ответ Vision API."""

    if not content or not content.strip():
        return

    temporary_path = cache_path.with_suffix(".tmp")

    try:
        temporary_path.write_text(
            json.dumps(
                {"content": content},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        temporary_path.replace(cache_path)

    except OSError as exc:
        LOG.warning("Не удалось сохранить кэш Vision API: %s", exc)

        try:
            temporary_path.unlink(missing_ok=True)
        except OSError:
            pass


def call_vision_api(
    provider: str,
    system_prompt: str,
    user_content: list[dict[str, Any]],
    force_refresh: bool = False,
) -> str:
    api_url, api_key, model = get_provider_config(provider)

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        "temperature": 0.2,
        "response_format": {"type": "json_object"},
    }

    cache_path = get_vision_cache_path(
        provider=provider,
        api_url=api_url,
        model=model,
        system_prompt=system_prompt,
        user_content=user_content,
        payload=payload,
    )

    # Проверяем кэш до обращения к API.
    cached_content = None if force_refresh else load_vision_cache(cache_path)

    if force_refresh:
        LOG.info("Принудительное обновление кэша Vision API: %s.", cache_path.name[:12])

    if cached_content is not None:
        LOG.info(
            "%s: использован кэш Vision API (%s).",
            provider,
            cache_path.name[:12],
        )
        return cached_content

    LOG.info(
        "%s: кэш не найден, отправляем запрос в Vision API.",
        provider,
    )

    headers = {"Content-Type": "application/json"}

    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    response = post_with_retries(
        api_url=api_url,
        headers=headers,
        payload=payload,
        timeout=VISION_API_TIMEOUT,
        provider=provider,
    )

    # Некоторые OpenAI-compatible API не поддерживают response_format.
    if (
        response.status_code in (400, 422)
        and "response_format" in response.text.lower()
    ):
        response.close()

        LOG.warning(
            "%s: response_format не поддерживается. "
            "Повторяем запрос без этого параметра.",
            provider,
        )

        payload.pop("response_format", None)

        response = post_with_retries(
            api_url=api_url,
            headers=headers,
            payload=payload,
            timeout=VISION_API_TIMEOUT,
            provider=provider,
        )

    try:
        content = parse_api_response(response)
    finally:
        response.close()

    # Сохраняем только успешно полученный ответ.
    save_vision_cache(cache_path, content)

    return content

def describe_source(
    image: Image.Image, provider: str, force_refresh: bool = False
) -> dict[str, Any]:
    """Request 1: describe the image neutrally, without seeing the edit request."""
    LOG.info("Запрос 1/2: независимое описание исходного изображения...")

    content = call_vision_api(
        provider,
        DESCRIPTION_SYSTEM_PROMPT,
        [
            {
                "type": "text",
                "text": (
                    "Describe this source image using the required JSON schema. "
                    "Treat it as one continuous photograph unless clearly "
                    "visible separate image boundaries prove otherwise. "
                    "Do not invent multiple views or panels."
                ),
            },
            {
                "type": "image_url",
                "image_url": {"url": image_to_data_url(image)},
            },
        ],
        force_refresh=force_refresh,
    )

    return validate_source_description(extract_json_object(content))


def select_edit(
    image: Image.Image,
    source_description: dict[str, str],
    user_prompt: str,
    change_features: list[str],
    provider: str,
    change_hints: dict[str, str] | None = None,
    force_refresh: bool = False,
) -> str:
    """Request 2: choose one permitted edit; do not regenerate source description."""
    LOG.info("Запрос 2/2: выбор одного изменения с учётом --change-features...")

    allowed = ", ".join(change_features) if change_features else "(none)"
    locked = ", ".join(
        feature for feature in FEATURES if feature not in change_features
    )

    description_json = json.dumps(
        source_description,
        ensure_ascii=False,
        indent=2,
    )

    hints_json = json.dumps(
        change_hints or {},
        ensure_ascii=False,
        indent=2,
    )

    user_text = (
        "VISION-ONLY CONFIGURATION INSTRUCTIONS — addressed to YOU, Qwen Vision. "
        "Interpret these instructions and resolve all aesthetic choices yourself. "
        "Do not forward their wording to Qwen-Image-Edit.\n"
        + (user_prompt.strip() or "No edit was specified.")
        + "\n\nALLOWED FEATURES TO CHANGE (AUTHORITATIVE):\n"
        + allowed
        + "\n\nLOCKED FEATURES — MUST NOT CHANGE:\n"
        + locked
        + "\n\nCONFIG HINTS — INSTRUCTIONS FOR VISION ONLY, NOT DOWNSTREAM PROMPT TEXT:\n"
        + hints_json
        + "\nInterpret each hint as guidance for your own decision-making. "
          "If a hint delegates a choice to aesthetics or image context, make "
          "that choice yourself and state the concrete result. Never repeat "
          "the unresolved instruction in selected_edit. Preserve the intended "
          "meaning, but convert it into explicit visual properties.\n"
        + "\n\nNEUTRAL SOURCE IMAGE DESCRIPTION FROM REQUEST 1:\n"
        + description_json
        + "\n\nIMPORTANT: The source description is factual context. "
          "Do not invent a collage, composite, split-screen, multiple views, "
          "or additional camera angles. Treat the image as one continuous "
          "photograph unless the description clearly establishes otherwise.\n"
        + "\n\nChoose one focused edit from the user request. Use the image and "
          "description only to decide which allowed edit best fits. Do not "
          "describe or alter any locked feature. Return the required JSON."
    )

    content = call_vision_api(
        provider,
        EDIT_SYSTEM_PROMPT,
        [
            {"type": "text", "text": user_text},
            {
                "type": "image_url",
                "image_url": {"url": image_to_data_url(image)},
            },
        ],
        force_refresh=force_refresh,
    )

    data = extract_json_object(content)
    selected_edit = data.get("selected_edit", "")

    if not isinstance(selected_edit, str) or not selected_edit.strip():
        return "No permitted change was identified; preserve the source image."

    return selected_edit.strip()


def validate_source_description(data: dict[str, Any]) -> dict[str, str]:
    source = data.get("source_description")

    if not isinstance(source, dict):
        raise RuntimeError(
            "В ответе первого Vision-запроса отсутствует source_description."
        )

    normalized: dict[str, str] = {}

    for feature in FEATURES:
        value = source.get(feature, "")

        if not isinstance(value, str):
            raise RuntimeError(
                f"source_description.{feature} должен быть строкой."
            )

        normalized[feature] = value.strip()

    return normalized


def validate_analysis(
    source_description: dict[str, str],
    selected_edit: str,
    change_features: list[str],
) -> dict[str, Any]:
    # The first request describes all source features neutrally.
    # Mutable source features are omitted from the final source description.
    filtered = {
        feature: (
            "" if feature in change_features else source_description[feature]
        )
        for feature in FEATURES
    }

    return {
        "source_description": filtered,
        "selected_edit": selected_edit,
    }


def assemble_prompt(
    analysis: dict[str, Any],
    change_features: list[str],
    include_source_description: bool = True,
) -> tuple[str, str]:
    source = analysis["source_description"]

    # ВАЖНО: pose и camera намеренно оставлены.
    # Они нужны Qwen-Image-Edit для сохранения положения тела,
    # ракурса, перспективы и композиции исходного изображения.
    description_parts = [
        f"{FEATURE_LABELS[key]}: {source[key]}"
        for key in (
            "appearance",
            "expression",
            "clothing",
            "pose",
            "camera",
        )
        if source[key].strip()
    ]

    sections = []

    if include_source_description and description_parts:
        sections.append(
            "SOURCE IMAGE — PRESERVE THESE UNCHANGED DETAILS:\n"
            + "\n".join(description_parts)
        )

    if analysis["selected_edit"]:
        sections.append(
            "REQUESTED IMAGE EDIT:\n" + analysis["selected_edit"]
        )

    footer = build_footer(change_features)

    if footer:
        # This section is deliberately authored by Python, not Vision.
        # It is addressed directly to Qwen-Image-Edit and must remain separate
        # from the Vision-generated selected_edit text.
        sections.append(
            "PRESERVATION FOOTER — DIRECT INSTRUCTIONS TO QWEN-IMAGE-EDIT:\n"
            + footer
        )

    return "\n\n".join(sections).strip(), footer


def apply_replacements(prompt: str, replacements: Any) -> str:
    if replacements is None:
        return prompt

    if not isinstance(replacements, list):
        raise ValueError(
            "'replacements' должен быть списком пар [исходный, новый]."
        )

    for item in replacements:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(
                f"Некорректная замена {item!r}: ожидается [исходный, новый]."
            )

        original, replacement = item

        if not isinstance(original, str) or not isinstance(replacement, str):
            raise ValueError(
                f"Значения замены должны быть строками: {item!r}"
            )

        prompt = prompt.replace(original, replacement)

    return prompt




DEFAULT_IDEOGRAM_WORKFLOW = (
    "/media/chrono/a2234bb0-fba0-4d65-a4a9-edb7e4f20491"
    "/AI/Ideagram46/workflows/Ideogram46_API.json"
)
DEFAULT_COMFYUI_SERVER = "http://127.0.0.1:8188"


def create_ideogram_prompt(
    image: Image.Image,
    source_description: dict[str, str],
    user_prompt: str,
    change_features: list[str],
    change_hints: dict[str, str] | None,
    provider: str,
    force_refresh: bool = False,
) -> str:
    """Vision request 2: compose a detailed standalone Ideogram T2I prompt."""

    allowed = ", ".join(change_features) if change_features else "(none)"
    locked = ", ".join(
        feature for feature in FEATURES if feature not in change_features
    )

    user_text = (
        "SOURCE IMAGE DESCRIPTION (factual visual context):\n"
        + json.dumps(source_description, ensure_ascii=False, indent=2)
        + "\n\nUSER REQUEST:\n"
        + (user_prompt.strip() or "No additional scene request.")
        + "\n\nFEATURES ALLOWED TO CHANGE:\n"
        + allowed
        + "\n\nFEATURES THAT MUST FOLLOW THE SOURCE DESCRIPTION:\n"
        + locked
        + "\n\nEXPLICIT HINTS:\n"
        + json.dumps(change_hints or {}, ensure_ascii=False, indent=2)
        + "\n\nWrite a complete standalone Ideogram 4.6 text-to-image prompt. "
          "The final image generator will not receive the source image. "
          "Describe the full scene in concrete detail. Start exactly with "
          "'l3n0v0, candid-style professional photograph'. For locked features, "
          "translate the source description into positive visual details. "
          "For allowed features, follow the requested target and hints instead "
          "of conflicting source details. Do not add a preservation footer."
    )

    content = call_vision_api(
        provider,
        IDEOGRAM_PROMPT_SYSTEM,
        [
            {"type": "text", "text": user_text},
            {
                "type": "image_url",
                "image_url": {"url": image_to_data_url(image)},
            },
        ],
        force_refresh=force_refresh,
    )

    data = extract_json_object(content)
    prompt = data.get("ideogram_prompt", "")

    if not isinstance(prompt, str) or not prompt.strip():
        raise RuntimeError("Vision API не вернул непустой ideogram_prompt.")

    prompt = prompt.strip()

    required_prefix = "l3n0v0, candid-style professional photograph"
    if not prompt.lower().startswith(required_prefix.lower()):
        prompt = f"{required_prefix} {prompt}"

    return prompt


def comfyui_request_json(
    url: str,
    data: dict[str, Any] | None = None,
    timeout: int = 30,
) -> dict[str, Any]:
    headers = {}

    encoded = None
    if data is not None:
        encoded = json.dumps(data).encode("utf-8")
        headers["Content-Type"] = "application/json"

    request = Request(url, data=encoded, headers=headers)

    try:
        with urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8")
            return json.loads(raw) if raw else {}
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"ComfyUI HTTP {exc.code}: {body[:3000]}"
        ) from exc
    except URLError as exc:
        raise RuntimeError(
            f"Не удалось подключиться к ComfyUI ({url}): {exc.reason}. "
            "Проверь, что ComfyUI запущен."
        ) from exc


def generate_with_ideogram(
    prompt: str,
    ideogram_config: dict[str, Any],
) -> list[str]:
    """
    Запускает Ideogram 4.6 через ComfyUI API.
    Исходное изображение намеренно не загружается и не передаётся workflow.
    """

    workflow_path = Path(
        ideogram_config.get("workflow") or DEFAULT_IDEOGRAM_WORKFLOW
    ).expanduser()

    server = str(
        ideogram_config.get("server") or DEFAULT_COMFYUI_SERVER
    ).rstrip("/")

    timeout = int(ideogram_config.get("timeout", 3600))
    width = ideogram_config.get("width")
    height = ideogram_config.get("height")
    steps = ideogram_config.get("steps")
    seed = ideogram_config.get("seed")
    prefix = str(ideogram_config.get("prefix") or "Ideogram46_CLI")

    if not workflow_path.is_file():
        raise FileNotFoundError(
            f"Ideogram workflow не найден: {workflow_path}. "
            "Укажи путь в config.json: ideogram.workflow."
        )

    with workflow_path.open("r", encoding="utf-8") as file:
        graph = json.load(file)

    required_nodes = ("4", "5", "7", "8", "12")
    for node_id in required_nodes:
        if node_id not in graph:
            raise ValueError(
                f"В Ideogram workflow отсутствует обязательная нода {node_id}."
            )

    graph = copy.deepcopy(graph)

    # Positive prompt. No source image is uploaded or inserted into the graph.
    graph["4"]["inputs"]["text"] = prompt

    if seed is None or int(seed) < 0:
        seed_value = secrets.randbelow(2**64)
    else:
        seed_value = int(seed)

    graph["5"]["inputs"]["noise_seed"] = seed_value

    if width is not None:
        width = int(width)
        if width <= 0:
            raise ValueError("ideogram.width должен быть положительным.")
        graph["7"]["inputs"]["width"] = width
        graph["8"]["inputs"]["width"] = width

    if height is not None:
        height = int(height)
        if height <= 0:
            raise ValueError("ideogram.height должен быть положительным.")
        graph["7"]["inputs"]["height"] = height
        graph["8"]["inputs"]["height"] = height

    if steps is not None:
        steps = int(steps)
        if steps <= 0:
            raise ValueError("ideogram.steps должен быть положительным.")
        graph["7"]["inputs"]["steps"] = steps

    graph["12"]["inputs"]["filename_prefix"] = prefix

    client_id = str(uuid.uuid4())

    LOG.info("Ideogram 4.6 через ComfyUI: %s", server)
    LOG.info("Workflow: %s", workflow_path)
    LOG.info(
        "Параметры: %sx%s, steps=%s, seed=%s",
        graph["8"]["inputs"].get("width"),
        graph["8"]["inputs"].get("height"),
        graph["7"]["inputs"].get("steps"),
        seed_value,
    )
    LOG.info("Отправка workflow в ComfyUI...")

    result = comfyui_request_json(
        f"{server}/prompt",
        {"prompt": graph, "client_id": client_id},
        timeout=30,
    )

    prompt_id = result.get("prompt_id")
    if not prompt_id:
        raise RuntimeError(
            "ComfyUI не вернул prompt_id: "
            + json.dumps(result, ensure_ascii=False)[:2000]
        )

    LOG.info("ComfyUI prompt_id: %s", prompt_id)

    start = time.monotonic()
    last_status_log = -1

    while True:
        elapsed = time.monotonic() - start
        if elapsed > timeout:
            raise TimeoutError(
                f"Ideogram generation превысила timeout={timeout} сек."
            )

        history = comfyui_request_json(
            f"{server}/history/{prompt_id}",
            timeout=30,
        )

        if prompt_id in history:
            entry = history[prompt_id]
            status = entry.get("status", {})
            status_str = status.get("status_str", "")
            messages = status.get("messages", [])

            if status_str == "error":
                raise RuntimeError(
                    "ComfyUI execution error:\n"
                    + json.dumps(messages, ensure_ascii=False, indent=2)
                )

            if status.get("completed", False):
                output_paths: list[str] = []

                for output in entry.get("outputs", {}).values():
                    for image_info in output.get("images", []):
                        filename = image_info.get("filename")
                        subfolder = image_info.get("subfolder", "")
                        image_type = image_info.get("type", "output")

                        if not filename:
                            continue

                        relative_path = Path(subfolder) / filename
                        output_paths.append(
                            str(Path("output") / relative_path)
                            if image_type == "output"
                            else str(relative_path)
                        )

                if not output_paths:
                    LOG.warning(
                        "ComfyUI сообщил о завершении, но не вернул список "
                        "выходных изображений."
                    )

                return output_paths

        elapsed_int = int(elapsed)
        if elapsed_int != last_status_log:
            print(
                f"\\rIdeogram generating... {elapsed_int}s",
                end="",
                flush=True,
            )
            last_status_log = elapsed_int

        time.sleep(1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Анализ исходного фото и генерация через Qwen-Image-Edit "
            "Ideogram 4.6 либо только Vision-анализ."
        )
    )

    parser.add_argument(
        "image",
        type=Path,
        help="Исходное изображение для Vision-анализа. В Ideogram оно не передаётся.",
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Путь к config.json.",
    )

    parser.add_argument(
        "--engine",
        choices=("qwen", "ideogram", "none"),
        default=None,
        help="Движок: qwen, ideogram или none (только Vision-анализ). "
            "Перекрывает engine из config.json.",
    )

    parser.add_argument(
        "--provider",
        choices=("local", "groq"),
        default=None,
        help="Vision API provider для анализа исходного изображения.",
    )

    parser.add_argument(
        "--change-features",
        metavar="FEATURE[:HINT[+HINT]][,...]",
        default="",
        help=(
            "Например expression:flirty+smile,clothing:summer. "
            "Запятая разделяет features, '+' — hints одного feature."
        ),
    )

    parser.add_argument(
        "--force-vision-refresh",
        "--force-refresh-cache",
        dest="force_vision_refresh",
        action="store_true",
        help="Игнорировать существующий кэш и заново выполнить все необходимые Vision-запросы.",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Показать итоговый промпт без запуска генерации.",
    )

    parser.add_argument(
        "--save-analysis",
        type=Path,
        default=None,
        help="Сохранить JSON с результатами анализа.",
    )

    parser.add_argument(
        "--prompt-out",
        type=Path,
        default=None,
        help="Сохранить итоговый промпт в текстовый файл.",
    )

    return parser.parse_args()


def main() -> int:
    args = parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    if not args.image.is_file():
        LOG.error("Исходное изображение не найдено: %s", args.image)
        return 2

    try:
        config = load_config(args.config)

        engine = (
            args.engine
            or str(config.get("engine") or "qwen").strip().lower()
        )

        if engine not in ("qwen", "ideogram", "none"):
            raise ValueError(
                "engine в config.json должен быть 'qwen', 'ideogram' или 'none'."
            )

        user_prompt = str(config.get("user_prompt") or "")

        requested_changes = parse_change_features(args.change_features)
        change_features = list(requested_changes)

        change_hints = resolve_change_hints(
            requested_changes,
            config.get("hints", {}),
        )

        replacements = config.get("replacements") or []
        provider = args.provider

        with Image.open(args.image) as opened:
            source_image = ImageOps.exif_transpose(opened).convert("RGB").copy()

        LOG.info("Движок генерации: %s", engine)

        LOG.info(
            "Features разрешённые к изменению: %s",
            ", ".join(
                (
                    f"{feature}:{'+'.join(requested_changes[feature])}"
                    if requested_changes[feature]
                    else f"{feature} (без hint)"
                )
                for feature in change_features
            ) if change_features else "(нет)",
        )

        if change_hints:
            LOG.info(
                "Загруженные hints:\n%s",
                json.dumps(change_hints, ensure_ascii=False, indent=2),
            )

        if engine == "none":
            # Режим только анализа: вызываем describe_source(), результат
            # сохраняется в существующий Vision-кэш. Никаких следующих
            # Vision-запросов и никаких генераторов не запускаем.
            if provider is None:
                raise ValueError(
                    "Для engine=none необходим Vision provider. "
                    "Укажи --provider groq или --provider local."
                )

            LOG.info(
                "Режим только Vision: выполняются оба Vision-запроса через %s. ",
                provider,
            )
            # Запрос 1: нейтральное описание исходного изображения.
            source_description = describe_source(source_image, provider, args.force_vision_refresh)

            # Запрос 2: выбор одного изменения по user_prompt и hints.
            # Результат сохраняется в анализе, но не превращается в промпт
            # для Qwen/Ideogram и не отправляется ни в один генератор.
            selected_edit = select_edit(
                source_image,
                source_description,
                user_prompt,
                change_features,
                provider,
                change_hints,
                args.force_vision_refresh,
            )

            analysis = {
                "source_description": source_description,
                "selected_edit": selected_edit,
            }
            footer = ""
            final_prompt = ""

        elif engine == "ideogram":
            # Для Ideogram исходная картинка нужна Vision API как контекст.
            # Сам ComfyUI/Ideogram получит только текстовый prompt.
            if provider is None:
                raise ValueError(
                    "Для Ideogram необходим Vision-анализ исходного фото. "
                    "Укажи --provider groq или --provider local."
                )

            LOG.info(
                "Шаг 1/2: описание исходного изображения через %s...",
                provider,
            )
            source_description = describe_source(source_image, provider, args.force_vision_refresh)

            LOG.info(
                "Шаг 2/2: создание подробного text-to-image промпта "
                "для Ideogram 4.6..."
            )
            final_prompt = create_ideogram_prompt(
                image=source_image,
                source_description=source_description,
                user_prompt=user_prompt,
                change_features=change_features,
                change_hints=change_hints,
                provider=provider,
                force_refresh=args.force_vision_refresh,
            )

            # В Ideogram не используем Qwen preservation footer:
            # вся информация о неизменяемых чертах уже развёрнута
            # в самостоятельное описание сцены.
            analysis = {
                "source_description": source_description,
                "selected_edit": "",
                "ideogram_prompt": final_prompt,
            }
            footer = ""

        else:
            if provider is None:
                # Совместимый с прежним CLI режим без LLM.
                LOG.info("Provider не выбран: автономный режим без LLM.")

                if not change_hints:
                    raise ValueError(
                        "В автономном режиме необходимо указать хотя бы один hint. "
                        "Пример: --change-features expression:flirty,clothing:skirt"
                    )

                if set(change_hints) != set(change_features):
                    missing = [
                        feature
                        for feature in change_features
                        if feature not in change_hints
                    ]
                    raise ValueError(
                        "Для каждого изменяемого feature нужен hint. "
                        "Не указаны: " + ", ".join(missing)
                    )

                selected_edit = build_hint_only_edit(change_hints)

                analysis = {
                    "source_description": {
                        feature: "" for feature in FEATURES
                    },
                    "selected_edit": selected_edit,
                }

                final_prompt, footer = assemble_prompt(
                    analysis,
                    change_features,
                    include_source_description=False,
                )

            else:
                LOG.info(
                    "Анализ изображения через %s Vision API...",
                    provider,
                )

                source_description = describe_source(source_image, provider, args.force_vision_refresh)

                selected_edit = select_edit(
                    source_image,
                    source_description,
                    user_prompt,
                    change_features,
                    provider,
                    change_hints,
                    args.force_vision_refresh,
                )

                analysis = validate_analysis(
                    source_description,
                    selected_edit,
                    change_features,
                )

                final_prompt, footer = assemble_prompt(
                    analysis,
                    change_features,
                    include_source_description=True,
                )

        final_prompt = apply_replacements(final_prompt, replacements)

        print("\n" + "=" * 72)
        print("ОПИСАНИЕ ИСХОДНОГО ИЗОБРАЖЕНИЯ")
        print("=" * 72)

        if provider is None:
            print("Пропущено: автономный режим без Vision API.")
        else:
            for key in FEATURES:
                value = analysis["source_description"][key]
                label = FEATURE_LABELS[key].upper()
                print(f"\n[{label}]\n{value or '(пусто)'}")

        if engine == "none":
            print("\n" + "=" * 72)
            print("ВЫБРАННОЕ ИЗМЕНЕНИЕ (VISION, ЗАПРОС 2/2)")
            print("=" * 72 + "\n" + analysis["selected_edit"])
            LOG.info(
                "Оба Vision-запроса завершены. Результаты доступны в кэше; "
                "генерация и отправка промпта отключены."
            )
        elif engine == "qwen":
            print("\n" + "=" * 72)
            print("ВЫБРАННОЕ ИЗМЕНЕНИЕ")
            print("=" * 72 + "\n" + analysis["selected_edit"])

            print("\n" + "=" * 72)
            print("АВТОМАТИЧЕСКИЙ ФУТЕР")
            print("=" * 72 + "\n" + (footer or "(пусто)"))
            prompt_title = "ИТОГОВЫЙ ПРОМПТ ДЛЯ QWEN-IMAGE-EDIT"
        else:
            prompt_title = "ПОЛНЫЙ TEXT-TO-IMAGE ПРОМПТ ДЛЯ IDEOGRAM 4.6"

        if engine != "none":
            print("\n" + "=" * 72)
            print(prompt_title)
            print("=" * 72 + "\n")
            print(final_prompt)
            print("\n" + "=" * 72)

        if args.save_analysis:
            args.save_analysis.parent.mkdir(
                parents=True,
                exist_ok=True,
            )
            args.save_analysis.write_text(
                json.dumps(
                    {
                        **analysis,
                        "engine": engine,
                        "change_features": change_features,
                        "change_hints": change_hints,
                        "generated_footer": footer,
                        "provider": provider,
                        "source_image": str(args.image.resolve()),
                        "source_image_sent_to_generator": engine == "qwen",
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            LOG.info("JSON анализа сохранён: %s", args.save_analysis)

        if engine == "none":
            return 0

        if args.prompt_out:
            args.prompt_out.parent.mkdir(
                parents=True,
                exist_ok=True,
            )
            args.prompt_out.write_text(
                final_prompt,
                encoding="utf-8",
            )
            LOG.info("Итоговый промпт сохранён: %s", args.prompt_out)

        if args.dry_run:
            LOG.info("Режим dry-run: генерация пропущена.")
            return 0

        if engine == "ideogram":
            ideogram_config = config.get("ideogram", {})
            if not isinstance(ideogram_config, dict):
                raise ValueError("'ideogram' в config.json должен быть объектом.")

            LOG.info(
                "Запуск Ideogram 4.6. Исходное изображение в ComfyUI "
                "не отправляется."
            )
            output_paths = generate_with_ideogram(
                final_prompt,
                ideogram_config,
            )

            for output_path in output_paths:
                LOG.info("Ideogram output: %s", output_path)

            LOG.info("Генерация Ideogram завершена.")
            return 0

        # Qwen: сохраняем существующий WebUI generation integration,
        # включая unload_llama_server() / POST /unload внутри функции.
        generation = config["generation"]

        LOG.info("Запуск Qwen-Image-Edit...")

        output, output_path = generate_single_image_sync(
            img_obj=source_image,
            explicit_path=args.image.resolve(),
            prompt=final_prompt,
            negative_prompt=str(generation.get("negative_prompt", "")),
            max_mp=float(generation.get("max_mp", DEFAULT_MAX_MP)),
            max_side=int(generation.get("max_side", DEFAULT_MAX_SIDE)),
            cfg_scale=float(generation.get("cfg_scale", DEFAULT_CFG)),
            steps=int(generation.get("steps", DEFAULT_STEPS)),
            sampling_method=str(
                generation.get("sampling_method", DEFAULT_SAMPLER)
            ),
            seed=int(generation.get("seed", DEFAULT_SEED)),
            offload_to_cpu=bool(
                generation.get("offload_to_cpu", DEFAULT_OFFLOAD_TO_CPU)
            ),
            vae_tiling=bool(
                generation.get("vae_tiling", DEFAULT_VAE_TILING)
            ),
            sd_cli_path=str(
                generation.get("sd_cli_path", DEFAULT_SD_CLI)
            ),
            diffusion_model=str(
                generation.get("diffusion_model", DEFAULT_DIFFUSION)
            ),
            qwen2vl_model=str(
                generation.get("qwen2vl_model", DEFAULT_QWEN2VL)
            ),
            mmproj_model=str(
                generation.get("mmproj_model", DEFAULT_MMPROJ)
            ),
            vae_model=str(
                generation.get("vae_model", DEFAULT_VAE)
            ),
            output_dir_override=str(
                generation.get("output_dir", "")
            ),
            progress=None,
            status_prefix="CLI",
        )

        LOG.info(
            "Готово: %s (%sx%s)",
            output_path,
            output.width,
            output.height,
        )

        return 0

    except KeyboardInterrupt:
        LOG.warning("Остановлено пользователем.")
        return 130

    except Exception as exc:
        LOG.exception("Ошибка CLI: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
