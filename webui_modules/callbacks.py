from __future__ import annotations

from pathlib import Path

from PIL import Image
import gradio as gr

from .image_utils import decode_source_file
from .metadata import extract_png_metadata

VALID_SAMPLERS = {"euler", "heun", "dpm2", "dpm++2s_a", "dpm++2m", "lcm"}


def on_png_info_change(png_img: Image.Image | None):
    return extract_png_metadata(png_img)


def send_params_to_target(
    parsed_state: dict | None, png_img: Image.Image | None,
    current_prompt: str, current_negative_prompt: str,
    current_max_mp: float, current_max_side: int, current_seed: int,
    current_cfg: float, current_steps: int, current_sampler: str,
    current_image: Image.Image | None, current_video: str | None, target_mode: str,
):
    parsed = dict(parsed_state or {})
    if not parsed and png_img is not None:
        _, parsed = extract_png_metadata(png_img)
    new_prompt = parsed.get("prompt") or current_prompt
    new_negative = parsed.get("negative_prompt", current_negative_prompt)
    new_max_mp = float(parsed["max_mp"]) if parsed.get("max_mp") is not None else current_max_mp
    new_max_side = int(parsed["max_side"]) if parsed.get("max_side") is not None else current_max_side
    new_seed = int(parsed["seed"]) if parsed.get("seed") is not None else current_seed
    new_cfg = float(parsed["cfg_scale"]) if parsed.get("cfg_scale") is not None else current_cfg
    new_steps = int(parsed["steps"]) if parsed.get("steps") is not None else current_steps
    sampler = str(parsed.get("sampling_method") or current_sampler)
    new_sampler = sampler if sampler in VALID_SAMPLERS else current_sampler
    restored_path, restored_kind = decode_source_file(parsed.get("source_file"))
    out_image, out_video = current_image, current_video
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
        new_prompt, new_negative, new_max_mp, new_max_side, new_seed,
        new_cfg, new_steps, new_sampler, out_image, out_video,
        gr.Tabs(selected=tab),
    )
