
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image
import gradio as gr

from .image_utils import decode_source_file
from .metadata import extract_png_metadata
from .constructor_state import (
    normalize_state,
    base64_to_image,
)

VALID_SAMPLERS = {
    "euler",
    "heun",
    "dpm2",
    "dpm++2s_a",
    "dpm++2m",
    "lcm",
}


def _get_constructor_data(
    png_img: Image.Image | None,
    parsed_metadata: dict | None = None,
) -> dict | None:
    if png_img is None:
        return None

    info = png_img.info or {}

    raw_constructor = info.get("qwen_constructor")

    if isinstance(raw_constructor, str) and raw_constructor.strip():
        try:
            data = json.loads(raw_constructor)

            if isinstance(data, dict):
                return data

        except Exception:
            pass

    if isinstance(raw_constructor, dict):
        return raw_constructor

    raw_edit_meta = info.get("qwen_edit_meta")

    if isinstance(raw_edit_meta, str) and raw_edit_meta.strip():
        try:
            edit_meta = json.loads(raw_edit_meta)

            if isinstance(edit_meta, dict):
                candidate = edit_meta.get("constructor")

                if isinstance(candidate, dict):
                    return candidate

        except Exception:
            pass

    if isinstance(raw_edit_meta, dict):
        candidate = raw_edit_meta.get("constructor")

        if isinstance(candidate, dict):
            return candidate

    parsed = parsed_metadata or {}

    candidate = parsed.get("constructor")

    if isinstance(candidate, dict):
        return candidate

    return None


def on_png_info_change(png_img: Image.Image | None):
    info_text, parsed = extract_png_metadata(png_img)

    constructor_data = _get_constructor_data(
        png_img,
        parsed,
    )

    if not isinstance(constructor_data, dict):
        return info_text, parsed

    original_prompt = str(
        constructor_data.get("original_prompt") or ""
    ).strip()

    final_prompt = str(
        constructor_data.get("final_prompt") or ""
    ).strip()

    sections = []

    if original_prompt:
        sections.append(
            "=== Исходный промпт конструктора ===\n"
            + original_prompt
        )

    if final_prompt:
        sections.append(
            "=== Промпт после обработки AI ===\n"
            + final_prompt
        )

    if sections:
        info_text = (
            str(info_text or "").rstrip()
            + "\n\n"
            + "\n\n".join(sections)
        )

    return info_text, parsed


def send_params_to_target(
    parsed_state: dict | None,
    png_img: Image.Image | None,
    current_prompt: str,
    current_negative_prompt: str,
    current_max_mp: float,
    current_max_side: int,
    current_seed: int,
    current_cfg: float,
    current_steps: int,
    current_sampler: str,
    current_image: Image.Image | None,
    current_video: str | None,
    target_mode: str,
):
    parsed = dict(parsed_state or {})

    if not parsed and png_img is not None:
        _, parsed = extract_png_metadata(png_img)

    new_prompt = parsed.get("prompt") or current_prompt

    new_negative = parsed.get(
        "negative_prompt",
        current_negative_prompt,
    )

    new_max_mp = (
        float(parsed["max_mp"])
        if parsed.get("max_mp") is not None
        else current_max_mp
    )

    new_max_side = (
        int(parsed["max_side"])
        if parsed.get("max_side") is not None
        else current_max_side
    )

    new_seed = (
        int(parsed["seed"])
        if parsed.get("seed") is not None
        else current_seed
    )

    new_cfg = (
        float(parsed["cfg_scale"])
        if parsed.get("cfg_scale") is not None
        else current_cfg
    )

    new_steps = (
        int(parsed["steps"])
        if parsed.get("steps") is not None
        else current_steps
    )

    sampler = str(
        parsed.get("sampling_method") or current_sampler
    )

    new_sampler = (
        sampler
        if sampler in VALID_SAMPLERS
        else current_sampler
    )

    restored_path, restored_kind = decode_source_file(
        parsed.get("source_file")
    )

    out_image = current_image
    out_video = current_video

    if restored_path:
        if restored_kind == "video":
            out_video = restored_path
        else:
            with Image.open(restored_path) as restored:
                out_image = restored.copy()

    if target_mode == "video":
        tab = 0

        if restored_path and restored_kind != "video":
            out_video = restored_path

    else:
        tab = 1

        if restored_path and restored_kind == "video":
            out_image = None

    return (
        new_prompt,
        new_negative,
        new_max_mp,
        new_max_side,
        new_seed,
        new_cfg,
        new_steps,
        new_sampler,
        out_image,
        out_video,
        gr.Tabs(selected=tab),
    )


def send_constructor_to_target(
    png_img: Image.Image | None,
    current_source_image: Image.Image | None,
):
    """
    Восстанавливает состояние конструктора из PNG.

    Поддерживаются оба формата:
    - отдельное поле qwen_constructor;
    - constructor внутри qwen_edit_meta.

    Восстанавливаются исходные части конструктора.
    final_prompt используется только для отображения в PNG Info.
    """

    if png_img is None:
        raise gr.Error("Сначала загрузите PNG.")

    _, parsed_metadata = extract_png_metadata(png_img)

    constructor_data = _get_constructor_data(
        png_img,
        parsed_metadata,
    )

    if not isinstance(constructor_data, dict):
        raise gr.Error(
            "В этом PNG не найдены метаданные конструктора."
        )

    blocks = constructor_data.get("blocks")

    if not isinstance(blocks, list) or not blocks:
        raise gr.Error(
            "Метаданные найдены, но список частей конструктора отсутствует."
        )

    restored_state = normalize_state({
        "version": constructor_data.get("version", 1),
        "blocks": blocks,
    })

    source_image = current_source_image

    source_b64 = constructor_data.get("source_image_b64")

    if source_b64:
        source_image = base64_to_image(source_b64)

        if source_image is None:
            raise gr.Error(
                "Состояние конструктора найдено, "
                "но исходное изображение повреждено или не читается."
            )

    return (
        restored_state,
        restored_state,
        source_image,
        gr.Tabs(selected=3),
    )
