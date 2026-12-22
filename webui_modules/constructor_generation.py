
from __future__ import annotations

import logging
from pathlib import Path

import gradio as gr
from PIL import Image, ImageOps

from .generation import generate_single_image_sync
from .constructor_state import (
    normalize_state,
    build_positive_prompt,
    image_to_base64,
)
from .constructor_ai import refine_prompt_with_ai
from .constructor_images import (
    compose_reference_image,
    add_constructor_metadata,
)

logger = logging.getLogger(__name__)




def _apply_constructor_aspect_ratio(image: Image.Image, mode: str) -> Image.Image:
    """Центрально кадрирует исходник под выбранные пропорции без растяжения."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    if mode in (None, "", "original", "Как в оригинале"):
        return image

    width, height = image.size
    landscape = width >= height

    if mode in ("1:1", "square"):
        target_ratio = 1.0
    elif mode in ("16:9", "landscape"):
        target_ratio = 16 / 9 if landscape else 9 / 16
    elif mode in ("9:16", "portrait"):
        target_ratio = 9 / 16 if landscape else 16 / 9
    else:
        return image

    current_ratio = width / height
    if current_ratio > target_ratio:
        new_width = max(1, round(height * target_ratio))
        left = (width - new_width) // 2
        crop_box = (left, 0, left + new_width, height)
    else:
        new_height = max(1, round(width / target_ratio))
        top = (height - new_height) // 2
        crop_box = (0, top, width, top + new_height)

    return image.crop(crop_box)


def run_constructor_generation(
    source_image,
    builder_state: dict,
    use_ai: bool,
    prompt_ai_provider: str,
    negative_prompt: str,
    output_dir_override: str,
    max_mp: float,
    max_side: int,
    aspect_ratio: str,
    cfg_scale: float,
    steps: int,
    sampling_method: str,
    seed: int,
    offload_to_cpu: bool,
    vae_tiling: bool,
    sd_cli_path: str,
    diffusion_model: str,
    qwen2vl_model: str,
    mmproj_model: str,
    vae_model: str,
    progress: gr.Progress = gr.Progress(track_tqdm=False),
):
    if source_image is None:
        raise gr.Error("Загрузите исходное изображение.")

    state = normalize_state(builder_state)

    original_prompt = build_positive_prompt(state)

    if not original_prompt:
        raise gr.Error("Заполните хотя бы одну часть промпта.")

    final_prompt = original_prompt

    if use_ai:
        try:
            progress(
                0.02,
                desc="Обработка промпта через AI...",
            )

            final_prompt = refine_prompt_with_ai(
                original_prompt,
                provider=prompt_ai_provider,
            )

            # Показываем именно тот текст, который пойдёт в генерацию.
            gr.Info(
                "Промпт после обработки AI:\n\n"
                + final_prompt
            )

        except gr.Error:
            raise

        except Exception as exc:
            logger.exception(
                "Ошибка обработки промпта через AI"
            )

            raise gr.Error(
                f"Ошибка обработки промпта через AI: {exc}"
            ) from exc

    progress(
        0.04,
        desc="Компоновка изображения и референсов...",
    )

    # Меняем пропорции именно исходной области до добавления референсов.
    # Ограничения max_side/max_mp применяются позднее в prepare_input_image.
    source_for_generation = _apply_constructor_aspect_ratio(
        source_image,
        aspect_ratio,
    )

    combined, crop_fraction = compose_reference_image(
        source_for_generation,
        state,
    )

    # Сохраняем оба варианта промпта:
    # original_prompt — исходный текст частей конструктора;
    # final_prompt — текст, который реально передан генератору.
    constructor_data = {
        "version": 1,
        "blocks": state["blocks"],
        "source_image_b64": image_to_base64(source_image),
        "original_prompt": original_prompt,
        "final_prompt": final_prompt,
        "negative_prompt": negative_prompt or "",
        "ai_enabled": bool(use_ai),
        "ai_provider": (
            prompt_ai_provider if use_ai else None
        ),
        "crop_fraction": crop_fraction,
        "aspect_ratio": aspect_ratio or "original",
    }

    try:
        output, output_path = generate_single_image_sync(
            img_obj=combined,
            explicit_path=None,
            prompt=final_prompt,
            negative_prompt=negative_prompt or "",
            max_mp=max_mp,
            max_side=max_side,
            cfg_scale=cfg_scale,
            steps=int(steps),
            sampling_method=sampling_method,
            seed=int(seed),
            offload_to_cpu=offload_to_cpu,
            vae_tiling=vae_tiling,
            sd_cli_path=sd_cli_path,
            diffusion_model=diffusion_model,
            qwen2vl_model=qwen2vl_model,
            mmproj_model=mmproj_model,
            vae_model=vae_model,
            output_dir_override=output_dir_override,
            progress=progress,
            base_fraction=0.05,
            span_fraction=0.95,
            status_prefix="Конструктор",
        )

        if crop_fraction < 1.0:
            crop_width = max(
                1,
                min(
                    output.width,
                    round(output.width * crop_fraction),
                ),
            )

            output = output.crop(
                (0, 0, crop_width, output.height)
            )

        add_constructor_metadata(
            Path(output_path),
            output,
            constructor_data,
        )

        progress(
            1.0,
            desc="Готово",
        )

        return output, str(output_path)

    except gr.Error:
        raise

    except Exception as exc:
        logger.exception(
            "Ошибка генерации конструктора"
        )

        raise gr.Error(str(exc)) from exc
