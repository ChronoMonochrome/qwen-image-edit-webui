from __future__ import annotations

import json
import logging
import os
import re
import tempfile
from pathlib import Path

from PIL import Image, PngImagePlugin

from .config import TMP_DIR
from .image_utils import encode_source_file

logger = logging.getLogger(__name__)


def embed_png_metadata(
    img_path: Path, prompt: str, negative_prompt: str, cfg_scale: float, steps: int,
    sampling_method: str, seed: int, model_path: str, max_mp: float, max_side: int,
    source_blob: dict | None = None,
) -> None:
    if not img_path.exists():
        return
    model_name = Path(model_path).name if model_path else ""
    meta = {
        "prompt": prompt, "negative_prompt": negative_prompt,
        "cfg_scale": float(cfg_scale), "steps": int(steps),
        "sampling_method": str(sampling_method), "seed": int(seed),
        "model": model_name, "max_mp": float(max_mp), "max_side": int(max_side),
    }
    if source_blob:
        meta["source_file"] = source_blob
    infotext = prompt
    if negative_prompt.strip():
        infotext += f"\nNegative prompt: {negative_prompt.strip()}"
    infotext += (
        f"\nSteps: {int(steps)}, Sampler: {sampling_method}, CFG scale: {cfg_scale}, "
        f"Seed: {int(seed)}, Model: {model_name}, MaxMP: {max_mp}, MaxSide: {int(max_side)}"
    )
    if source_blob and source_blob.get("name"):
        infotext += f", Source: {source_blob['name']} ({source_blob.get('kind', 'file')})"
    with Image.open(img_path) as im:
        pnginfo = PngImagePlugin.PngInfo()
        for key, value in (im.info or {}).items():
            if isinstance(value, str) and key not in {"parameters", "qwen_edit_meta"}:
                pnginfo.add_text(key, value)
        pnginfo.add_text("parameters", infotext)
        pnginfo.add_text("qwen_edit_meta", json.dumps(meta, ensure_ascii=False))
        fd, tmp_name = tempfile.mkstemp(prefix="qwen_meta_", suffix=".png", dir=str(TMP_DIR))
        os.close(fd)
        tmp_path = Path(tmp_name)
        im.save(tmp_path, format="PNG", pnginfo=pnginfo, optimize=False)
    tmp_path.replace(img_path)


def extract_png_metadata(pil_img: Image.Image | None) -> tuple[str, dict]:
    if pil_img is None:
        return "", {}
    info = pil_img.info or {}
    parsed: dict = {}
    if "qwen_edit_meta" in info:
        try:
            value = json.loads(info["qwen_edit_meta"])
            if isinstance(value, dict):
                parsed.update(value)
        except Exception:
            logger.debug("Не удалось разобрать qwen_edit_meta", exc_info=True)
    raw_params = info.get("parameters", "")
    if isinstance(raw_params, str) and raw_params.strip():
        lines = raw_params.strip().splitlines()
        param_idx = next((i for i, line in enumerate(lines) if re.search(r"\bSteps:\s*\d+", line)), None)
        if not parsed.get("prompt"):
            prompt_lines = lines[:param_idx] if param_idx is not None else lines
            if prompt_lines and prompt_lines[0].startswith("Negative prompt:"):
                parsed["prompt"] = ""
            else:
                neg_idx = next((i for i, line in enumerate(prompt_lines) if line.startswith("Negative prompt:")), None)
                parsed["prompt"] = "\n".join(prompt_lines[:neg_idx] if neg_idx is not None else prompt_lines).strip()
        if not parsed.get("negative_prompt"):
            neg_line = next((i for i, line in enumerate(lines) if line.startswith("Negative prompt:")), None)
            if neg_line is not None:
                parsed["negative_prompt"] = "\n".join(
                    [lines[neg_line][len("Negative prompt:"):].strip()]
                    + (lines[neg_line + 1:param_idx] if param_idx is not None else lines[neg_line + 1:])
                ).strip()
        param_line = lines[param_idx] if param_idx is not None else raw_params
        patterns = {
            "steps": (r"\bSteps:\s*(\d+)", int),
            "cfg_scale": (r"\bCFG scale:\s*([0-9]+(?:\.[0-9]+)?)", float),
            "sampling_method": (r"\bSampler:\s*([^,]+)", str),
            "seed": (r"\bSeed:\s*(-?\d+)", int),
            "max_mp": (r"\bMaxMP:\s*([0-9]+(?:\.[0-9]+)?)", float),
            "max_side": (r"\bMaxSide:\s*(\d+)", int),
        }
        for key, (pattern, cast) in patterns.items():
            if key not in parsed:
                match = re.search(pattern, param_line)
                if match:
                    parsed[key] = cast(match.group(1).strip())
    if raw_params:
        display = str(raw_params).strip()
    elif parsed:
        display = json.dumps({k: v for k, v in parsed.items() if k != "source_file"}, ensure_ascii=False, indent=2)
    else:
        display = "Метаданные генерации в файле не найдены."
    if isinstance(parsed.get("source_file"), dict):
        src = parsed["source_file"]
        approx_kb = (len(src.get("data_b64") or "") * 3 / 4) / 1024.0
        display += f"\nВстроенный исходник: {src.get('name', 'source')} (~{approx_kb:.1f} КБ)"
    return display, parsed
