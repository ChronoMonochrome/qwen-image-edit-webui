from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import requests
from PIL import Image, ImageOps

from .config import (
    BASE_DIR, TMP_DIR, LLAMA_UNLOAD_URL, DEFAULT_MAX_MP, DEFAULT_MAX_SIDE,
    DEFAULT_CFG, DEFAULT_STEPS, DEFAULT_SAMPLER, DEFAULT_SEED,
    DEFAULT_OFFLOAD_TO_CPU, DEFAULT_VAE_TILING, DEFAULT_SD_CLI,
    DEFAULT_DIFFUSION, DEFAULT_QWEN2VL, DEFAULT_MMPROJ, DEFAULT_VAE,
)
from .image_utils import encode_source_file, next_output_path, prepare_input_image, resolve_output_dir
from .metadata import embed_png_metadata
from .video import parse_sd_progress

logger = logging.getLogger(__name__)


def unload_llama_server(url: str = LLAMA_UNLOAD_URL, timeout: float = 15.0) -> None:
    """Выгружает мультимодальную модель llama-server перед генерацией."""
    try:
        response = requests.post(url, timeout=timeout)
        response.raise_for_status()
        logger.info("llama-server unload requested")
    except requests.RequestException as exc:
        logger.warning("Не удалось отправить запрос выгрузки llama-server: %s", exc)


def build_sd_cli_cmd(
    sd_cli_path: str, diffusion_model: str, qwen2vl_model: str, mmproj_model: str,
    vae_model: str, prepared_in: Path, prompt: str, negative_prompt: str,
    cfg_scale: float, steps: int, sampling_method: str, seed: int,
    offload_to_cpu: bool, vae_tiling: bool, out_file: Path,
) -> list[str]:
    cmd = [
        sd_cli_path, "--diffusion-model", diffusion_model,
        "--qwen2vl", qwen2vl_model, "--qwen2vl_vision", mmproj_model,
        "--vae", vae_model, "-r", str(prepared_in), "-p", prompt.strip(),
        "--cfg-scale", str(cfg_scale), "--steps", str(int(steps)),
        "--sampling-method", sampling_method, "-o", str(out_file),
    ]
    if negative_prompt and negative_prompt.strip():
        cmd.extend(["-n", negative_prompt.strip()])
    if int(seed) >= 0:
        cmd.extend(["-s", str(int(seed))])
    if offload_to_cpu:
        cmd.append("--offload-to-cpu")
    if vae_tiling:
        cmd.append("--vae-tiling")
    return cmd


def run_sd_cli_single(
    cmd: list[str], out_file: Path, total_steps: int, progress,
    base_fraction: float, span_fraction: float, status_prefix: str,
    meta_kwargs: dict,
) -> Image.Image:
    tail: list[str] = []
    proc = subprocess.Popen(
        cmd, cwd=str(BASE_DIR), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1,
    )
    assert proc.stdout is not None
    for raw_line in proc.stdout:
        line = raw_line.strip()
        if not line:
            continue
        tail.append(line)
        if len(tail) > 15:
            tail.pop(0)
        if progress is not None:
            fraction = parse_sd_progress(line, total_steps)
            if fraction is not None:
                progress(min(0.999, max(0.0, base_fraction + span_fraction * fraction)), desc=f"{status_prefix} — {line[:80]}")
    rc = proc.wait()
    if rc != 0 or not out_file.exists():
        raise RuntimeError(f"sd-cli завершился с кодом {rc}.\n" + "\n".join(tail[-6:]))
    embed_png_metadata(out_file, **meta_kwargs)
    with Image.open(out_file) as saved:
        return saved.copy()


def generate_single_image_sync(
    img_obj: Image.Image, explicit_path: Path | None, prompt: str,
    negative_prompt: str = "", max_mp: float = DEFAULT_MAX_MP,
    max_side: int = DEFAULT_MAX_SIDE, cfg_scale: float = DEFAULT_CFG,
    steps: int = DEFAULT_STEPS, sampling_method: str = DEFAULT_SAMPLER,
    seed: int = DEFAULT_SEED, offload_to_cpu: bool = DEFAULT_OFFLOAD_TO_CPU,
    vae_tiling: bool = DEFAULT_VAE_TILING, sd_cli_path: str = DEFAULT_SD_CLI,
    diffusion_model: str = DEFAULT_DIFFUSION, qwen2vl_model: str = DEFAULT_QWEN2VL,
    mmproj_model: str = DEFAULT_MMPROJ, vae_model: str = DEFAULT_VAE,
    output_dir_override: str = "", progress=None, base_fraction: float = 0.05,
    span_fraction: float = 0.95, status_prefix: str = "Генерация",
) -> tuple[Image.Image, Path]:
    """Общая синхронная генерация для WebUI и Telegram."""
    clean_prompt = prompt.strip()
    clean_negative = (negative_prompt or "").strip()
    if not clean_prompt:
        raise ValueError("Пустой промпт.")
    unload_llama_server()
    for label, value in [
        ("sd-cli", sd_cli_path), ("diffusion-model", diffusion_model),
        ("qwen2vl", qwen2vl_model), ("qwen2vl_vision", mmproj_model), ("vae", vae_model),
    ]:
        if not Path(value).exists():
            raise FileNotFoundError(f"Не найден путь [{label}]: {value}")

    raw_src_path = explicit_path
    temp_raw_path: Path | None = None
    if raw_src_path is None:
        fd, raw_name = tempfile.mkstemp(prefix="qwen_raw_", suffix=".png", dir=str(TMP_DIR))
        os.close(fd)
        temp_raw_path = Path(raw_name)
        ImageOps.exif_transpose(img_obj).convert("RGB").save(temp_raw_path, format="PNG", optimize=False)
        raw_src_path = temp_raw_path
    source_blob = encode_source_file(raw_src_path, "image")
    meta_kwargs = {
        "prompt": clean_prompt, "negative_prompt": clean_negative,
        "cfg_scale": cfg_scale, "steps": int(steps),
        "sampling_method": sampling_method, "seed": int(seed),
        "model_path": diffusion_model, "max_mp": float(max_mp),
        "max_side": int(max_side), "source_blob": source_blob,
    }
    out_file = next_output_path(resolve_output_dir(output_dir_override), clean_prompt)
    prepared_in: Path | None = None
    try:
        prepared_in = prepare_input_image(img_obj, max_mp, max_side)
        cmd = build_sd_cli_cmd(
            sd_cli_path, diffusion_model, qwen2vl_model, mmproj_model, vae_model,
            prepared_in, clean_prompt, clean_negative, cfg_scale, int(steps),
            sampling_method, int(seed), offload_to_cpu, vae_tiling, out_file,
        )
        result = run_sd_cli_single(
            cmd, out_file, int(steps), progress, base_fraction, span_fraction,
            status_prefix, meta_kwargs,
        )
        return result, out_file
    finally:
        for path in (prepared_in, temp_raw_path):
            try:
                if path:
                    path.unlink(missing_ok=True)
            except OSError:
                pass
