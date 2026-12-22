#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CLI для Qwen-Image-Edit на основе вкладки «Конструктор» из WebUI.

Пример config.json:
{
  "provider": "groq",
  "user_prompt": "Варианты изменений ...",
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

Запуск без LLM:
    python cli_qwen_image_edit.py --change-features expression:flirty,clothing:skirt input.png

Несколько hints:
    python cli_qwen_image_edit.py --change-features expression:flirty+smile,clothing:skirt+boots input.png

С Vision API:
    python cli_qwen_image_edit.py --change-features expression:flirty,clothing:skirt --provider groq input.png

Переменные API и пути моделей берутся из .env так же, как в WebUI.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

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


LOG = logging.getLogger("qwen_constructor_cli")
DEFAULT_CONFIG_PATH = BASE_DIR / "config.json"

DEFAULT_CONFIG: dict[str, Any] = {
    "provider": "groq",
    "user_prompt": "",
    "footer": (
        "Keep all visual elements not explicitly requested to change "
        "exactly identical to the source image."
    ),
    "generation": {},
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
- camera: framing, viewpoint, camera angle, perspective, composition, crop,
  background and lighting.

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
You are a prompt engineer specialized in Qwen-Image-Edit.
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
allowed to change. In particular, if pose is NOT allowed to change, the edit
must explicitly preserve the original pose and must not introduce any
alternative pose, action, gesture or body arrangement. The same rule applies
to every other locked feature.

Explicit change hints, if provided, are authoritative target descriptions.
Use all supplied hints for their respective features. Do not replace them
with a different style, interpretation or alternative. When multiple hints
are supplied for one feature, combine them into one coherent result while
preserving the meaning of every hint.

Select a single focused change. If the user offers several alternatives,
select one compatible alternative rather than merging them. Ignore all
requested changes to locked features. If no compatible requested edit exists,
return a concise statement that no permitted change was found.

Return ONLY valid JSON with exactly this schema:
{
  "selected_edit": "..."
}
Do not return source description or footer. Do not add markdown, comments or
explanations. Write the selected edit in precise fluent English suitable
for Qwen-Image-Edit.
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


def call_vision_api(
    provider: str,
    system_prompt: str,
    user_content: list[dict[str, Any]],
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

    headers = {"Content-Type": "application/json"}

    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    response = requests.post(
        api_url,
        headers=headers,
        json=payload,
        timeout=VISION_API_TIMEOUT,
    )

    if response.status_code in (400, 422) and "response_format" in response.text:
        payload.pop("response_format", None)
        response = requests.post(
            api_url,
            headers=headers,
            json=payload,
            timeout=VISION_API_TIMEOUT,
        )

    try:
        response.raise_for_status()
    except requests.HTTPError as exc:
        raise RuntimeError(
            f"Vision API HTTP {response.status_code}: {response.text[:2000]}"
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


def describe_source(image: Image.Image, provider: str) -> dict[str, Any]:
    """Request 1: describe the image neutrally, without seeing the edit request."""
    LOG.info("Запрос 1/2: независимое описание исходного изображения...")

    content = call_vision_api(
        provider,
        DESCRIPTION_SYSTEM_PROMPT,
        [
            {
                "type": "text",
                "text": "Describe this source image using the required JSON schema.",
            },
            {
                "type": "image_url",
                "image_url": {"url": image_to_data_url(image)},
            },
        ],
    )

    return validate_source_description(extract_json_object(content))


def select_edit(
    image: Image.Image,
    source_description: dict[str, str],
    user_prompt: str,
    change_features: list[str],
    provider: str,
    change_hints: dict[str, str] | None = None,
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
        "USER EDIT INSTRUCTION (may contain several alternatives):\n"
        + (user_prompt.strip() or "No edit was specified.")
        + "\n\nALLOWED FEATURES TO CHANGE (AUTHORITATIVE):\n"
        + allowed
        + "\n\nLOCKED FEATURES — MUST NOT CHANGE:\n"
        + locked
        + "\n\nEXPLICIT CHANGE HINTS (already resolved from config.json):\n"
        + hints_json
        + "\nUse each supplied hint description as the requested target for its feature. "
          "Do not replace it with a different style or alternative.\n"
        + "\n\nNEUTRAL SOURCE IMAGE DESCRIPTION FROM REQUEST 1:\n"
        + description_json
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
    # The first request describes all source features neutrally. Only here,
    # after request 2 has selected an edit, mutable source features are omitted.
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

    description_parts = [
        f"{FEATURE_LABELS[key]}: { source[key]}"
        for key in ["appearance", "expression", "clothing"]
        if key not in change_features and source[key].strip()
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
        sections.append("PRESERVATION FOOTER:\n" + footer)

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Анализ исходного изображения и генерация через Qwen-Image-Edit."
    )

    parser.add_argument(
        "image",
        type=Path,
        help="Путь к исходному изображению.",
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Путь к config.json (по умолчанию рядом с cli.py).",
    )

    parser.add_argument(
        "--provider",
        choices=("local", "groq"),
        default=None,
        help=(
            "Vision API provider. Если не указан, используется автономный "
            "режим только с hints из config.json."
        ),
    )

    parser.add_argument(
        "--change-features",
        metavar="FEATURE[:HINT[+HINT]][,...]",
        default="",
        help=(
            "Разрешённые изменения, например "
            "expression:flirty+smile,clothing:skirt+boots. "
            "Запятая разделяет features, '+' разделяет hints одного feature. "
            "Hint берётся из config.json: hints.<feature>.<hint>. "
            "Можно указать feature без hint, например pose,camera."
        ),
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Только получить и показать итоговый промпт, без генерации.",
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

        user_prompt = str(config.get("user_prompt") or "")

        requested_changes = parse_change_features(args.change_features)
        change_features = list(requested_changes)

        change_hints = resolve_change_hints(
            requested_changes,
            config.get("hints", {}),
        )

        replacements = config.get("replacements") or []

        # Важно: provider из config.json намеренно не используется.
        # Без явного CLI-параметра --provider включается режим без LLM.
        provider = args.provider

        with Image.open(args.image) as opened:
            source_image = ImageOps.exif_transpose(opened).convert("RGB").copy()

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
                "Загруженные описания hints:\n%s",
                json.dumps(change_hints, ensure_ascii=False, indent=2),
            )

        if provider is None:
            # -------------------------------------------------
            # HINT-ONLY MODE: no Vision API / no LLM requests.
            # -------------------------------------------------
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
                    "В автономном режиме для каждого изменяемого feature "
                    "нужен hint. Не указаны hints для: "
                    f"{', '.join(missing)}"
                )

            selected_edit = build_hint_only_edit(change_hints)

            # No source description is included in hint-only mode.
            analysis = {
                "source_description": {
                    feature: ""
                    for feature in FEATURES
                },
                "selected_edit": selected_edit,
            }

            final_prompt, footer = assemble_prompt(
                analysis,
                change_features,
                include_source_description=False,
            )

        else:
            # -------------------------------------------------
            # VISION MODE: existing two-request workflow.
            # -------------------------------------------------
            LOG.info("Анализ изображения через %s Vision API...", provider)

            # Request 1 is deliberately blind to the user's edit prompt.
            source_description = describe_source(source_image, provider)

            # Request 2 receives the description + edit prompt and may select
            # only changes explicitly enabled by --change-features.
            selected_edit = select_edit(
                source_image,
                source_description,
                user_prompt,
                change_features,
                provider,
                change_hints,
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
                omitted = "(исключено: feature разрешён к изменению)"
                print(f"\n[{label}]\n{value or omitted}")

        print("\n" + "=" * 72)
        print("ВЫБРАННОЕ ИЗМЕНЕНИЕ")
        print("=" * 72 + "\n" + analysis["selected_edit"])

        print("\n" + "=" * 72)
        print("АВТОМАТИЧЕСКИЙ ФУТЕР")
        print("=" * 72 + "\n" + (footer or "(пусто)"))

        print("\n" + "=" * 72)
        print("ИТОГОВЫЙ ПРОМПТ ДЛЯ QWEN-IMAGE-EDIT")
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
                        "change_features": change_features,
                        "change_hints": change_hints,
                        "generated_footer": footer,
                        "provider": provider,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )

            LOG.info("JSON анализа сохранён: %s", args.save_analysis)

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

        generation = config["generation"]

        LOG.info("Запуск Qwen-Image-Edit...")

        # generate_single_image_sync() из существующего проекта вызывает
        # unload_llama_server() непосредственно перед подготовкой и запуском
        # sd-cli. Это сохраняет обязательный POST на /unload.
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
