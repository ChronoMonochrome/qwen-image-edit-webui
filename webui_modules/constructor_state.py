from __future__ import annotations

import base64
import copy
import io
import json
import logging
import os
import re
import tempfile
import uuid
from pathlib import Path

import gradio as gr
from PIL import Image, ImageOps, PngImagePlugin

from .config import TMP_DIR

logger = logging.getLogger(__name__)

DEFAULT_BLOCKS = ["Внешность", "Одежда", "Поза", "Камера"]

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
                {
                    "name": str(p.get("name") or "Preset"),
                    "prompt": str(p.get("prompt") or ""),
                    "sample_b64": str(p.get("sample_b64") or ""),
                }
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
    result = copy.deepcopy(normalize_state(state))

    for block in result["blocks"]:
        if block["id"] != block_id:
            continue

        if preset_name == "—":
            block["selected_preset"] = ""
            break

        preset = next(
            (
                p for p in block["presets"]
                if p["name"] == preset_name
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

    for block in result["blocks"]:
        if block["id"] != block_id:
            continue

        block["name"] = (
            (block_name or "").strip()
            or "Новая часть"
        )

        preset = {
            "name": name,
            "prompt": (prompt or "").strip(),
            "sample_b64": image_to_base64(sample),
        }

        existing = next(
            (
                p for p in block["presets"]
                if p["name"] == name
            ),
            None,
        )

        if existing:
            existing.update(preset)
        else:
            block["presets"].append(preset)

        block["prompt"] = preset["prompt"]
        block["sample_b64"] = preset["sample_b64"]
        block["selected_preset"] = name

        break

    return result


def delete_preset(
    state: dict,
    block_id: str,
    preset_name: str,
) -> dict:
    result = copy.deepcopy(normalize_state(state))

    if not preset_name or preset_name == "—":
        return result

    for block in result["blocks"]:
        if block["id"] != block_id:
            continue

        block["presets"] = [
            p for p in block["presets"]
            if p["name"] != preset_name
        ]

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
