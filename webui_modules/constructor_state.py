
from __future__ import annotations

import base64
import copy
import io
import json
import logging
import os
import tempfile
import threading
import uuid
from pathlib import Path

import gradio as gr
from PIL import Image, ImageOps

from .config import CONSTRUCTOR_PRESETS_FILE, TMP_DIR

logger = logging.getLogger(__name__)

DEFAULT_BLOCKS = [
    "Внешность",
    "Одежда",
    "Поза",
    "Камера",
]

_PRESETS_LOCK = threading.RLock()


def new_block(name: str = "Новая часть") -> dict:
    return {
        "id": uuid.uuid4().hex,
        "name": name,
        "prompt": "",
        "sample_b64": "",
        "selected_preset": "",
        "presets": [],
    }


def default_builder_state() -> dict:
    return {
        "version": 1,
        "blocks": [
            new_block(name)
            for name in DEFAULT_BLOCKS
        ],
    }


def _normalize_preset(preset: dict) -> dict:
    return {
        "name": str(preset.get("name") or "Preset").strip(),
        "prompt": str(preset.get("prompt") or ""),
        "sample_b64": str(preset.get("sample_b64") or ""),
    }


def _normalize_library(data: dict | None) -> dict:
    """
    Внутренний формат файла:

    {
        "version": 1,
        "blocks": {
            "Внешность": [
                {
                    "name": "Blonde girl",
                    "prompt": "...",
                    "sample_b64": "..."
                }
            ]
        }
    }
    """
    if not isinstance(data, dict):
        data = {}

    raw_blocks = data.get("blocks", {})

    if not isinstance(raw_blocks, dict):
        raw_blocks = {}

    blocks = {}

    for block_name, presets in raw_blocks.items():
        name = str(block_name or "").strip()

        if not name or not isinstance(presets, list):
            continue

        normalized = []

        for item in presets:
            if not isinstance(item, dict):
                continue

            preset = _normalize_preset(item)

            if preset["name"]:
                normalized.append(preset)

        blocks[name] = normalized

    return {
        "version": 1,
        "blocks": blocks,
    }


def _read_preset_library() -> dict:
    path = CONSTRUCTOR_PRESETS_FILE

    if not path.is_file():
        return _normalize_library({})

    try:
        data = json.loads(
            path.read_text(encoding="utf-8")
        )

        return _normalize_library(data)

    except Exception:
        logger.exception(
            "Не удалось прочитать библиотеку пресетов: %s",
            path,
        )

        raise gr.Error(
            "Не удалось прочитать файл библиотеки пресетов. "
            f"Проверьте {path}."
        )


def _write_preset_library(library: dict) -> None:
    """
    Атомарная запись: сначала временный файл,
    затем os.replace(). Это защищает JSON от частичной записи.
    """
    path = CONSTRUCTOR_PRESETS_FILE
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = json.dumps(
        _normalize_library(library),
        ensure_ascii=False,
        indent=2,
    )

    fd, temp_name = tempfile.mkstemp(
        prefix=f".{path.stem}_",
        suffix=".tmp",
        dir=str(path.parent),
    )

    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            file.write(payload)
            file.flush()
            os.fsync(file.fileno())

        os.replace(temp_name, path)

    except Exception:
        try:
            os.unlink(temp_name)
        except OSError:
            pass

        logger.exception(
            "Не удалось сохранить библиотеку пресетов: %s",
            path,
        )

        raise gr.Error(
            f"Не удалось сохранить библиотеку пресетов: {path}"
        )


def load_presets_from_disk(state: dict | None = None) -> dict:
    """
    Загружает пресеты с диска в состояние конструктора.

    Именно содержимое файла является источником вариантов
    для выпадающих списков.
    """
    result = copy.deepcopy(
        normalize_state(state)
        if state is not None
        else default_builder_state()
    )

    with _PRESETS_LOCK:
        library = _read_preset_library()

    disk_blocks = library["blocks"]

    for block in result["blocks"]:
        block_name = block["name"]

        block["presets"] = copy.deepcopy(
            disk_blocks.get(block_name, [])
        )

        selected = block.get("selected_preset") or ""

        if selected and not any(
            preset["name"] == selected
            for preset in block["presets"]
        ):
            block["selected_preset"] = ""

    return result


def normalize_state(state: dict | None) -> dict:
    if not isinstance(state, dict):
        return default_builder_state()

    blocks = state.get("blocks")

    if not isinstance(blocks, list):
        return default_builder_state()

    result = {
        "version": 1,
        "blocks": [],
    }

    for item in blocks:
        if not isinstance(item, dict):
            continue

        presets = item.get("presets", [])

        if not isinstance(presets, list):
            presets = []

        result["blocks"].append({
            "id": str(item.get("id") or uuid.uuid4().hex),
            "name": str(item.get("name") or "Новая часть"),
            "prompt": str(item.get("prompt") or ""),
            "sample_b64": str(item.get("sample_b64") or ""),
            "selected_preset": str(item.get("selected_preset") or ""),
            "presets": [
                _normalize_preset(p)
                for p in presets
                if isinstance(p, dict)
            ],
        })

    if not result["blocks"]:
        result = default_builder_state()

    return result


def image_to_base64(image: Image.Image | None) -> str:
    if image is None:
        return ""

    buffer = io.BytesIO()

    ImageOps.exif_transpose(image).convert("RGB").save(
        buffer,
        format="PNG",
        optimize=True,
    )

    return base64.b64encode(
        buffer.getvalue()
    ).decode("ascii")


def base64_to_image(value: str | None) -> Image.Image | None:
    if not value:
        return None

    try:
        raw = base64.b64decode(value)

        with Image.open(io.BytesIO(raw)) as image:
            return image.convert("RGB").copy()

    except Exception:
        logger.warning(
            "Не удалось восстановить изображение пресета",
            exc_info=True,
        )
        return None


def update_block(
    state: dict,
    block_id: str,
    **changes,
) -> dict:
    result = copy.deepcopy(normalize_state(state))

    for block in result["blocks"]:
        if block["id"] == block_id:
            block.update(changes)
            break

    return result


def add_block(state: dict) -> dict:
    result = copy.deepcopy(normalize_state(state))
    result["blocks"].append(new_block())

    return result


def remove_block(state: dict, block_id: str) -> dict:
    result = copy.deepcopy(normalize_state(state))

    result["blocks"] = [
        block
        for block in result["blocks"]
        if block["id"] != block_id
    ]

    if not result["blocks"]:
        result["blocks"].append(new_block())

    return result


def select_preset(
    state: dict,
    block_id: str,
    preset_name: str,
) -> dict:
    # Перед выбором перечитываем библиотеку с диска.
    result = load_presets_from_disk(state)

    for block in result["blocks"]:
        if block["id"] != block_id:
            continue

        if preset_name == "—" or not preset_name:
            block["selected_preset"] = ""
            break

        preset = next(
            (
                item for item in block["presets"]
                if item["name"] == preset_name
            ),
            None,
        )

        if preset is not None:
            block["selected_preset"] = preset_name
            block["prompt"] = preset["prompt"]
            block["sample_b64"] = preset["sample_b64"]

        break

    return result


def save_preset(
    state: dict,
    block_id: str,
    block_name: str,
    preset_name: str,
    prompt: str,
    sample: Image.Image | None,
) -> dict:
    result = copy.deepcopy(normalize_state(state))

    name = (preset_name or "").strip()

    if not name:
        raise gr.Error("Введите название пресета.")

    target_block = next(
        (
            block for block in result["blocks"]
            if block["id"] == block_id
        ),
        None,
    )

    if target_block is None:
        raise gr.Error(
            "Не удалось найти часть конструктора для сохранения пресета."
        )

    category = (
        (block_name or "").strip()
        or "Новая часть"
    )

    prompt_text = (prompt or "").strip()
    sample_b64 = image_to_base64(sample)

    with _PRESETS_LOCK:
        library = _read_preset_library()
        presets = library["blocks"].setdefault(category, [])

        existing = next(
            (
                item for item in presets
                if item["name"].casefold() == name.casefold()
            ),
            None,
        )

        if existing is not None:
            # Если новое изображение не передали, сохраняем старый образец.
            if not sample_b64:
                sample_b64 = existing.get("sample_b64", "")

            existing.update({
                "name": name,
                "prompt": prompt_text,
                "sample_b64": sample_b64,
            })

        else:
            presets.append({
                "name": name,
                "prompt": prompt_text,
                "sample_b64": sample_b64,
            })

        _write_preset_library(library)

        # Берём обратно именно сохранённую версию.
        saved_presets = copy.deepcopy(
            library["blocks"][category]
        )

    target_block["name"] = category
    target_block["presets"] = saved_presets
    target_block["prompt"] = prompt_text
    target_block["sample_b64"] = sample_b64
    target_block["selected_preset"] = name

    return result


def delete_preset(
    state: dict,
    block_id: str,
    preset_name: str,
) -> dict:
    result = copy.deepcopy(normalize_state(state))

    if not preset_name or preset_name == "—":
        return load_presets_from_disk(result)

    target_block = next(
        (
            block for block in result["blocks"]
            if block["id"] == block_id
        ),
        None,
    )

    if target_block is None:
        raise gr.Error(
            "Не удалось найти часть конструктора."
        )

    category = target_block["name"]

    with _PRESETS_LOCK:
        library = _read_preset_library()
        presets = library["blocks"].get(category, [])

        library["blocks"][category] = [
            item for item in presets
            if item["name"].casefold() != preset_name.casefold()
        ]

        if not library["blocks"][category]:
            library["blocks"].pop(category, None)

        _write_preset_library(library)

    # После удаления перечитываем актуальную библиотеку.
    result = load_presets_from_disk(result)

    for block in result["blocks"]:
        if block["id"] == block_id:
            if block["selected_preset"] == preset_name:
                block["selected_preset"] = ""

            break

    return result


def export_builder_json(state: dict) -> str:
    state = normalize_state(state)

    fd, filename = tempfile.mkstemp(
        prefix="qwen_constructor_",
        suffix=".json",
        dir=str(TMP_DIR),
    )

    os.close(fd)

    Path(filename).write_text(
        json.dumps(
            state,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    return filename


def import_builder_json(filename: str | None) -> dict:
    if not filename:
        raise gr.Error("Выберите JSON-файл.")

    try:
        data = json.loads(
            Path(filename).read_text(encoding="utf-8")
        )

        return normalize_state(data)

    except Exception as exc:
        raise gr.Error(
            f"Ошибка загрузки JSON: {exc}"
        ) from exc


def build_positive_prompt(state: dict) -> str:
    state = normalize_state(state)

    parts = []

    for block in state["blocks"]:
        prompt = (block.get("prompt") or "").strip()

        if prompt:
            parts.append(prompt)

    return ", ".join(parts)
