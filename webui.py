from __future__ import annotations

import base64
import io
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import zlib
from pathlib import Path

import gradio as gr
import requests
from PIL import Image, ImageOps, PngImagePlugin

from tg_bot import start_telegram_bot
from tunnel_ngrok import start_ngrok_tunnel, stop_ngrok_tunnel

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
TMP_DIR = BASE_DIR / "_webui_tmp"
TMP_DIR.mkdir(parents=True, exist_ok=True)


def _parse_bool(val: str | bool | None, default: bool = False) -> bool:
    if isinstance(val, bool):
        return val
    if val is None:
        return default
    value = str(val).strip().lower()
    if value in {"1", "true", "yes", "on", "y", "да"}:
        return True
    if value in {"0", "false", "no", "off", "n", "нет"}:
        return False
    return default


def load_dotenv_file(dotenv_path: Path) -> dict[str, str]:
    """Load .env without overwriting variables already exported by the OS."""
    loaded: dict[str, str] = {}
    if dotenv_path.is_file():
        for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key, value = key.strip(), value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
                value = value[1:-1]
            loaded[key] = value
            os.environ.setdefault(key, value)
    merged = dict(loaded)
    merged.update(os.environ)
    return merged


def _resolve_path_from_env(env_map: dict[str, str], key: str, default_rel: str) -> str:
    raw = (env_map.get(key) or "").strip()
    path = Path(raw).expanduser() if raw else BASE_DIR / default_rel
    if not path.is_absolute():
        path = (BASE_DIR / path).resolve()
    return str(path)


ENV_CONFIG = load_dotenv_file(BASE_DIR / ".env")
DEFAULT_SD_CLI = _resolve_path_from_env(ENV_CONFIG, "SD_CLI_PATH", "../stable-diffusion.cpp/build/bin/sd-cli")
DEFAULT_DIFFUSION = _resolve_path_from_env(
    ENV_CONFIG, "DIFFUSION_MODEL", "qwen-edit-rapid/qwen-rapid-nsfw-v9.0-Q4_K_M.gguf"
)
DEFAULT_QWEN2VL = _resolve_path_from_env(
    ENV_CONFIG, "QWEN2VL_MODEL", "qwen-edit-rapid/Qwen2.5-VL-7B-Instruct-abliterated.Q4_K_M.gguf"
)
DEFAULT_MMPROJ = _resolve_path_from_env(
    ENV_CONFIG,
    "MMPROJ_MODEL",
    "qwen-edit-rapid/Qwen2.5-VL-7B-Instruct-abliterated.mmproj-f16.gguf",
)
DEFAULT_VAE = _resolve_path_from_env(ENV_CONFIG, "VAE_MODEL", "qwen-edit-rapid/pig_qwen_image_vae_fp32-f16.gguf")
DEFAULT_MAX_MP = float((ENV_CONFIG.get("DEFAULT_MAX_MP") or "1.33").strip())
DEFAULT_MAX_SIDE = int(float((ENV_CONFIG.get("DEFAULT_MAX_SIDE") or "1333").strip()))
DEFAULT_STEPS = int(float((ENV_CONFIG.get("DEFAULT_STEPS") or "6").strip()))
DEFAULT_CFG = float((ENV_CONFIG.get("DEFAULT_CFG") or "1.0").strip())
DEFAULT_SAMPLER = (ENV_CONFIG.get("DEFAULT_SAMPLER") or "euler").strip()
DEFAULT_SEED = int(float((ENV_CONFIG.get("DEFAULT_SEED") or "-1").strip()))
DEFAULT_OFFLOAD_TO_CPU = _parse_bool(ENV_CONFIG.get("DEFAULT_OFFLOAD_TO_CPU"), True)
DEFAULT_VAE_TILING = _parse_bool(ENV_CONFIG.get("DEFAULT_VAE_TILING"), True)
SERVER_PORT = int(float((ENV_CONFIG.get("SERVER_PORT") or "7860").strip()))
LLAMA_UNLOAD_URL = (ENV_CONFIG.get("LLAMA_UNLOAD_URL") or "http://127.0.0.1:8080/unload").strip()

# Full OpenAI-compatible Chat Completions URL, e.g. http://127.0.0.1:8080/v1/chat/completions
VISION_API_URL = (ENV_CONFIG.get("VISION_API_URL") or "").strip()
VISION_API_KEY = (ENV_CONFIG.get("VISION_API_KEY") or "").strip()
VISION_API_MODEL = (ENV_CONFIG.get("VISION_API_MODEL") or "").strip()
VISION_API_TIMEOUT = float((ENV_CONFIG.get("VISION_API_TIMEOUT") or "1800").strip())


CUSTOM_HEAD_JS = r"""
<script>
(function() {
    if (window.__qwenImageDropPasteInstalled) return;
    window.__qwenImageDropPasteInstalled = true;
    function isVisible(el) {
        if (!el) return false;
        const r = el.getBoundingClientRect();
        const s = window.getComputedStyle(el);
        return r.width > 0 && r.height > 0 && s.display !== "none" && s.visibility !== "hidden";
    }
    function findTarget(clientX, clientY) {
        const wrappers = Array.from(document.querySelectorAll(".gr-image, [data-testid='image']")).filter(isVisible);
        if (typeof clientX === "number" && typeof clientY === "number") {
            const hit = wrappers.find(w => {
                const r = w.getBoundingClientRect();
                return clientX >= r.left && clientX <= r.right && clientY >= r.top && clientY <= r.bottom;
            });
            if (hit) return hit;
        }
        const active = document.activeElement;
        const closest = active && active.closest(".gr-image, [data-testid='image']");
        return closest && isVisible(closest) ? closest : (wrappers[0] || null);
    }
    function assign(container, files) {
        if (!container || !files || !files.length) return false;
        const f = Array.from(files).find(x => x && x.type && x.type.startsWith("image/"));
        const input = container.querySelector("input[type='file']");
        if (!f || !input) return false;
        const dt = new DataTransfer(); dt.items.add(f); input.files = dt.files;
        input.dispatchEvent(new Event("change", {bubbles:true}));
        input.dispatchEvent(new Event("input", {bubbles:true}));
        return true;
    }
    document.addEventListener("dragenter", e => {
        if (e.dataTransfer && Array.from(e.dataTransfer.types || []).includes("Files")) e.preventDefault();
    }, true);
    document.addEventListener("dragover", e => {
        if (e.dataTransfer && Array.from(e.dataTransfer.types || []).includes("Files")) {
            e.preventDefault(); e.dataTransfer.dropEffect = "copy";
        }
    }, true);
    document.addEventListener("drop", e => {
        const files = e.dataTransfer && e.dataTransfer.files;
        if (!files || !Array.from(files).some(f => f && f.type && f.type.startsWith("image/"))) return;
        e.preventDefault(); e.stopPropagation(); assign(findTarget(e.clientX, e.clientY), files);
    }, true);
    document.addEventListener("paste", e => {
        const items = e.clipboardData && e.clipboardData.items;
        if (!items) return;
        const files = [];
        for (const item of items) if (item.kind === "file" && item.type.startsWith("image/")) {
            const f = item.getAsFile(); if (f) files.push(f);
        }
        if (files.length && assign(findTarget(), files)) e.preventDefault();
    }, true);
})();
</script>
"""

CUSTOM_CSS = r"""
.gr-image:has(img) > label > span,
[data-testid="image"]:has(img) > label > span {
    opacity:  0; pointer-events: none; transition: opacity 0.15s ease;
}
.gr-image:has(img):hover > label > span,
[data-testid="image"]:has(img):hover > label > span { opacity: 0.9; }
"""


def unload_llama_server(url: str = LLAMA_UNLOAD_URL, timeout: float = 15.0) -> None:
    """Unload the multimodal llama-server model before Qwen-Image-Edit uses VRAM."""
    try:
        response = requests.post(url, timeout=timeout)
        response.raise_for_status()
        logger.info("llama-server unload requested")
    except requests.RequestException as exc:
        # The server may already be stopped/unloaded. Do not block image generation.
        logger.warning("Не удалось отправить запрос выгрузки llama-server: %s", exc)


def describe_image_with_vision(pil_img: Image.Image, user_instruction: str = "") -> str:
    """Ask a vision endpoint to create a Qwen-Image-Edit prompt from an image and optional edit instruction."""
    if not VISION_API_URL:
        raise RuntimeError("Не задан VISION_API_URL в .env (нужен полный URL /v1/chat/completions).")
    if not VISION_API_MODEL:
        raise RuntimeError("Не задан VISION_API_MODEL в .env (имя модели на OpenAI-compatible сервере).")

    image = ImageOps.exif_transpose(pil_img).convert("RGB")
    max_side = 1536
    if max(image.size) > max_side:
        scale = max_side / float(max(image.size))
        new_size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
        image = image.resize(new_size, Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=90, optimize=True)
    image_b64 = base64.b64encode(buffer.getvalue()).decode("ascii")

    system_prompt = (
        "You are an expert prompt writer for Qwen-Image-Edit. Inspect the supplied image and "
        "write a precise, self-contained visual description suitable to be used as the descriptive "
        "part of a Qwen-Image-Edit prompt. Describe only what is visibly present: main subject(s), "
        "their appearance, pose, clothing, objects, environment, background, composition, camera "
        "view, lighting, colors, and visual style. Preserve important spatial relationships and "
        "specific details. Follow the user's instruction if one is provided: it may request a "
        "change to the image, in which case incorporate that change into the final editing prompt "
        "while preserving all unmentioned visual details. If no change is requested, describe the "
        "image faithfully without introducing edits. Do not invent unrelated details, do not mention "
        "uncertainty, and do not add analysis, headings, labels, quotation marks, markdown, or "
        "explanations. Return ONLY the final prompt text in natural English, ready to paste into "
        "Qwen-Image-Edit."
    )
    payload = {
        "model": VISION_API_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (user_instruction or "").strip()
                        or "Опиши это изображение как промпт для Qwen-Image-Edit.",
                    },
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
                ],
            },
        ],
        "temperature": 0.2,
    }
    headers = {"Content-Type": "application/json"}
    if VISION_API_KEY:
        headers["Authorization"] = f"Bearer {VISION_API_KEY}"

    response = requests.post(
        VISION_API_URL,
        headers=headers,
        json=payload,
        timeout=VISION_API_TIMEOUT,
    )
    try:
        response.raise_for_status()
    except requests.HTTPError as exc:
        body = response.text[:1500]
        raise RuntimeError(f"Vision API вернул HTTP {response.status_code}: {body}") from exc

    data = response.json()
    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"Неожиданный формат ответа OpenAI-compatible API: {str(data)[:1000]}") from exc

    if isinstance(content, list):
        text_parts = [part.get("text", "") for part in content if isinstance(part, dict)]
        content = "\n".join(part for part in text_parts if part)
    result = str(content or "").strip()
    result = re.sub(r"^```(?:text|markdown)?\s*|\s*```$", "", result, flags=re.IGNORECASE).strip()
    if not result:
        raise RuntimeError("Vision-модель вернула пустой промпт.")
    return result


def slugify_name(text: str, max_len: int = 36, fallback: str = "edit") -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", text.strip().lower()).strip("-")
    return (slug or fallback)[:max_len].strip("-") or fallback


def sanitize_folder_name(name: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|]+', "_", name.strip()).strip(" .")
    return cleaned or "video_output"


def next_output_path(target_dir: Path, prompt: str, extra_tag: str = "") -> Path:
    target_dir.mkdir(parents=True, exist_ok=True)
    max_idx = 0
    for item in target_dir.iterdir():
        if item.is_file() and item.suffix.lower() == ".png":
            match = re.match(r"^(\d{3,})-", item.name)
            if match:
                max_idx = max(max_idx, int(match.group(1)))
    suffix = f"-{extra_tag}" if extra_tag else ""
    return target_dir / f"{max_idx + 1:03d}{suffix}-{slugify_name(prompt)}.png"


def prepare_input_image(pil_img: Image.Image, max_mp: float, max_side: int) -> Path:
    """EXIF transpose, RGB conversion, resize and align dimensions to multiples of 8."""
    img = ImageOps.exif_transpose(pil_img).convert("RGB")
    orig_w, orig_h = img.size
    orig_mp = (orig_w * orig_h) / 1_000_000.0
    scale = 1.0
    if max_mp > 0 and orig_mp > max_mp:
        scale = min(scale, (max_mp / orig_mp) ** 0.5)
    if max_side > 0 and max(orig_w, orig_h) > max_side:
        scale = min(scale, max_side / float(max(orig_w, orig_h)))
    if scale < 1.0:
        new_w = max(64, int(round(orig_w * scale / 8.0)) * 8)
        new_h = max(64, int(round(orig_h * scale / 8.0)) * 8)
        img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    else:
        aligned = (max(64, int(round(orig_w / 8.0)) * 8), max(64, int(round(orig_h / 8.0)) * 8))
        if aligned != img.size:
            img = img.resize(aligned, Image.Resampling.LANCZOS)
    fd, name = tempfile.mkstemp(prefix="qwen_in_", suffix=".png", dir=str(TMP_DIR))
    os.close(fd)
    path = Path(name)
    img.save(path, format="PNG", optimize=False)
    return path


def encode_source_file(source_path: Path | None, source_kind: str) -> dict | None:
    if source_path is None or not source_path.exists() or not source_path.is_file():
        return None
    raw = source_path.read_bytes()
    compressed = zlib.compress(raw, level=6)
    use_zlib = len(compressed) < len(raw)
    payload = compressed if use_zlib else raw
    return {
        "kind": source_kind,
        "name": source_path.name,
        "compressed": use_zlib,
        "data_b64": base64.b64encode(payload).decode("ascii"),
    }


def decode_source_file(source_blob: dict | None) -> tuple[str | None, str | None]:
    if not isinstance(source_blob, dict) or not source_blob.get("data_b64"):
        return None, None
    payload = base64.b64decode(source_blob["data_b64"].encode("ascii"))
    raw = zlib.decompress(payload) if source_blob.get("compressed") else payload
    name = sanitize_folder_name(str(source_blob.get("name") or "restored_source.png"))
    ext = Path(name).suffix or ".png"
    kind = str(source_blob.get("kind") or ("video" if ext.lower() in {".mp4", ".webm", ".mkv", ".mov", ".avi"} else "image"))
    folder = Path(tempfile.mkdtemp(prefix="qwen_src_", dir=str(TMP_DIR)))
    restored = folder / f"source{ext}"
    restored.write_bytes(raw)
    return str(restored), kind


def embed_png_metadata(
    img_path: Path,
    prompt: str,
    negative_prompt: str,
    cfg_scale: float,
    steps: int,
    sampling_method: str,
    seed: int,
    model_path: str,
    max_mp: float,
    max_side: int,
    source_blob: dict | None = None,
) -> None:
    if not img_path.exists():
        return
    model_name = Path(model_path).name if model_path else ""
    meta = {
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "cfg_scale": float(cfg_scale),
        "steps": int(steps),
        "sampling_method": str(sampling_method),
        "seed": int(seed),
        "model": model_name,
        "max_mp": float(max_mp),
        "max_side": int(max_side),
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
    shutil.move(str(tmp_path), str(img_path))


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
                    [lines[neg_line][len("Negative prompt:") :].strip()]
                    + (lines[neg_line + 1 : param_idx] if param_idx is not None else lines[neg_line + 1 :])
                ).strip()
        param_line = lines[param_idx] if param_idx is not None else raw_params
        if "steps" not in parsed:
            m = re.search(r"\bSteps:\s*(\d+)", param_line)
            if m:
                parsed["steps"] = int(m.group(1))
        if "cfg_scale" not in parsed:
            m = re.search(r"\bCFG scale:\s*([0-9]+(?:\.[0-9]+)?)", param_line)
            if m:
                parsed["cfg_scale"] = float(m.group(1))
        if "sampling_method" not in parsed:
            m = re.search(r"\bSampler:\s*([^,]+)", param_line)
            if m:
                parsed["sampling_method"] = m.group(1).strip()
        if "seed" not in parsed:
            m = re.search(r"\bSeed:\s*(-?\d+)", param_line)
            if m:
                parsed["seed"] = int(m.group(1))
        if "max_mp" not in parsed:
            m = re.search(r"\bMaxMP:\s*([0-9]+(?:\.[0-9]+)?)", param_line)
            if m:
                parsed["max_mp"] = float(m.group(1))
        if "max_side" not in parsed:
            m = re.search(r"\bMaxSide:\s*(\d+)", param_line)
            if m:
                parsed["max_side"] = int(m.group(1))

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


def resolve_output_dir(output_dir_override: str, video_stem: str | None = None) -> Path:
    if output_dir_override and output_dir_override.strip():
        path = Path(output_dir_override.strip()).expanduser()
        return path if path.is_absolute() else (BASE_DIR / path).resolve()
    return BASE_DIR / sanitize_folder_name(video_stem) if video_stem else BASE_DIR


def extract_video_frames(video_path: Path, interval_sec: float, work_dir: Path) -> list[tuple[int, float, Path]]:
    if interval_sec <= 0:
        raise ValueError("Интервал извлечения кадров должен быть больше 0 секунд.")
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("Не найден ffmpeg в PATH.")
    frames_dir = work_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    pattern = str(frames_dir / "frame_%04d.png")
    cmd = [ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-i", str(video_path), "-vf", f"fps={1.0 / interval_sec:.8f}", pattern]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode:
        raise RuntimeError(f"Ошибка ffmpeg: {proc.stderr.strip() or proc.returncode}")
    paths = sorted(frames_dir.glob("frame_*.png"))
    return [(i, (i - 1) * interval_sec, path) for i, path in enumerate(paths, 1)]


def parse_sd_progress(line: str, total_steps: int) -> float | None:
    match = re.search(r"(?:\bstep\s*)?(\d+)\s*/\s*(\d+)\b", line, flags=re.IGNORECASE)
    if match:
        cur, den = int(match.group(1)), int(match.group(2))
        if den > 0 and 0 <= cur <= den:
            return min(1.0, max(0.0, cur / den))
    match = re.search(r"(\d+(?:\.\d+)?)\s*%", line)
    if match:
        pct = float(match.group(1))
        if 0 <= pct <= 100:
            return pct / 100.0
    if total_steps > 0 and "sampling" in line.lower():
        return 0.05
    return None


def build_sd_cli_cmd(
    sd_cli_path: str,
    diffusion_model: str,
    qwen2vl_model: str,
    mmproj_model: str,
    vae_model: str,
    prepared_in: Path,
    prompt: str,
    negative_prompt: str,
    cfg_scale: float,
    steps: int,
    sampling_method: str,
    seed: int,
    offload_to_cpu: bool,
    vae_tiling: bool,
    out_file: Path,
) -> list[str]:
    cmd = [
        sd_cli_path,
        "--diffusion-model", diffusion_model,
        "--qwen2vl", qwen2vl_model,
        "--qwen2vl_vision", mmproj_model,
        "--vae", vae_model,
        "-r", str(prepared_in),
        "-p", prompt.strip(),
        "--cfg-scale", str(cfg_scale),
        "--steps", str(int(steps)),
        "--sampling-method", sampling_method,
        "-o", str(out_file),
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
    cmd: list[str],
    out_file: Path,
    total_steps: int,
    progress: gr.Progress | None,
    base_fraction: float,
    span_fraction: float,
    status_prefix: str,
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
    img_obj: Image.Image,
    explicit_path: Path | None,
    prompt: str,
    negative_prompt: str = "",
    max_mp: float = DEFAULT_MAX_MP,
    max_side: int = DEFAULT_MAX_SIDE,
    cfg_scale: float = DEFAULT_CFG,
    steps: int = DEFAULT_STEPS,
    sampling_method: str = DEFAULT_SAMPLER,
    seed: int = DEFAULT_SEED,
    offload_to_cpu: bool = DEFAULT_OFFLOAD_TO_CPU,
    vae_tiling: bool = DEFAULT_VAE_TILING,
    sd_cli_path: str = DEFAULT_SD_CLI,
    diffusion_model: str = DEFAULT_DIFFUSION,
    qwen2vl_model: str = DEFAULT_QWEN2VL,
    mmproj_model: str = DEFAULT_MMPROJ,
    vae_model: str = DEFAULT_VAE,
    output_dir_override: str = "",
    progress: gr.Progress | None = None,
    base_fraction: float = 0.05,
    span_fraction: float = 0.95,
    status_prefix: str = "Генерация",
) -> tuple[Image.Image, Path]:
    """Synchronous generation shared by WebUI and Telegram. Unloads llama-server first."""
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
        "prompt": clean_prompt,
        "negative_prompt": clean_negative,
        "cfg_scale": cfg_scale,
        "steps": int(steps),
        "sampling_method": sampling_method,
        "seed": int(seed),
        "model_path": diffusion_model,
        "max_mp": float(max_mp),
        "max_side": int(max_side),
        "source_blob": source_blob,
    }
    out_file = next_output_path(resolve_output_dir(output_dir_override), clean_prompt)
    prepared_in: Path | None = None
    try:
        prepared_in = prepare_input_image(img_obj, max_mp, max_side)
        cmd = build_sd_cli_cmd(
            sd_cli_path, diffusion_model, qwen2vl_model, mmproj_model, vae_model,
            prepared_in, clean_prompt, clean_negative, cfg_scale, int(steps), sampling_method,
            int(seed), offload_to_cpu, vae_tiling, out_file,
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


def run_generation(
    video_input: str | None,
    frame_interval_sec: float,
    image_pil: Image.Image | None,
    source_file_path: str,
    output_dir_override: str,
    prompt: str,
    negative_prompt: str,
    max_mp: float,
    max_side: int,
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
    if not prompt or not prompt.strip():
        raise gr.Error("Введите промпт.")
    clean_prompt = prompt.strip()
    clean_negative = (negative_prompt or "").strip()
    steps_int = int(steps)

    for label, value in [
        ("sd-cli", sd_cli_path), ("diffusion-model", diffusion_model),
        ("qwen2vl", qwen2vl_model), ("qwen2vl_vision", mmproj_model), ("vae", vae_model),
    ]:
        if not Path(value).exists():
            raise gr.Error(f"Не найден путь [{label}]: {value}")

    # Video: the llama-server is unloaded once before the frame batch, as before.
    if video_input and str(video_input).strip():
        unload_llama_server()
        video_path = Path(str(video_input).strip()).expanduser()
        if not video_path.is_absolute():
            video_path = (BASE_DIR / video_path).resolve()
        if not video_path.exists():
            raise gr.Error(f"Видеофайл не найден: {video_path}")
        target_folder = resolve_output_dir(output_dir_override, video_path.stem)
        work_dir = Path(tempfile.mkdtemp(prefix="qwen_vid_", dir=str(TMP_DIR)))
        try:
            progress(0.02, desc=f"Извлечение кадров каждые {float(frame_interval_sec):g} с...")
            frames = extract_video_frames(video_path, float(frame_interval_sec), work_dir)
            if not frames:
                raise gr.Error("Не удалось извлечь кадры из видео.")
            total = len(frames)
            last_img: Image.Image | None = None
            last_saved = ""
            for idx, approx_sec, frame_path in frames:
                base_frac = (idx - 1) / total
                span_frac = 1.0 / total
                label = f"Кадр {idx}/{total} (~{approx_sec:.1f} с)"
                progress(base_frac, desc=label)
                source_blob = encode_source_file(frame_path, "image")
                meta_kwargs = {
                    "prompt": clean_prompt,
                    "negative_prompt": clean_negative,
                    "cfg_scale": cfg_scale,
                    "steps": steps_int,
                    "sampling_method": sampling_method,
                    "seed": int(seed),
                    "model_path": diffusion_model,
                    "max_mp": float(max_mp),
                    "max_side": int(max_side),
                    "source_blob": source_blob,
                }
                with Image.open(frame_path) as frame:
                    prepared = prepare_input_image(frame, max_mp, max_side)
                out_file = next_output_path(target_folder, clean_prompt, f"f{idx:03d}-t{int(round(approx_sec)):04d}s")
                try:
                    cmd = build_sd_cli_cmd(
                        sd_cli_path, diffusion_model, qwen2vl_model, mmproj_model, vae_model,
                        prepared, clean_prompt, clean_negative, cfg_scale, steps_int,
                        sampling_method, int(seed), offload_to_cpu, vae_tiling, out_file,
                    )
                    last_img = run_sd_cli_single(
                        cmd, out_file, steps_int, progress, base_frac, span_frac, label, meta_kwargs
                    )
                    last_saved = str(out_file)
                    yield last_img, last_saved
                finally:
                    prepared.unlink(missing_ok=True)
            progress(1.0, desc=f"Готово: обработано кадров {total}/{total}")
            yield last_img, last_saved
        except gr.Error:
            raise
        except Exception as exc:
            raise gr.Error(str(exc)) from exc
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)
        return

    img_obj = image_pil
    explicit_path: Path | None = None
    if source_file_path and source_file_path.strip():
        candidate = Path(source_file_path.strip()).expanduser()
        if not candidate.is_absolute():
            candidate = (BASE_DIR / candidate).resolve()
        if not candidate.exists():
            raise gr.Error(f"Файл не найден: {candidate}")
        explicit_path = candidate
        with Image.open(explicit_path) as loaded:
            img_obj = loaded.copy()
    if img_obj is None:
        raise gr.Error("Загрузите видео, изображение или укажите путь к файлу.")
    try:
        progress(0.05, desc="Подготовка изображения...")
        output, path = generate_single_image_sync(
            img_obj=img_obj,
            explicit_path=explicit_path,
            prompt=clean_prompt,
            negative_prompt=clean_negative,
            max_mp=max_mp,
            max_side=max_side,
            cfg_scale=cfg_scale,
            steps=steps_int,
            sampling_method=sampling_method,
            seed=seed,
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
            status_prefix="Генерация",
        )
        progress(1.0, desc="Готово")
        yield output, str(path)
    except gr.Error:
        raise
    except Exception as exc:
        raise gr.Error(str(exc)) from exc


VALID_SAMPLERS = {"euler", "heun", "dpm2", "dpm++2s_a", "dpm++2m", "lcm"}


def on_png_info_change(png_img: Image.Image | None):
    text, parsed = extract_png_metadata(png_img)
    return text, parsed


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
        new_prompt, new_negative, new_max_mp, new_max_side, new_seed, new_cfg,
        new_steps, new_sampler, out_image, out_video, gr.Tabs(selected=tab),
    )


with gr.Blocks(title="Qwen-Image-Edit Rapid", head=CUSTOM_HEAD_JS, css=CUSTOM_CSS) as demo:
    gr.Markdown("### Qwen-Image-Edit Rapid (`sd-cli`)")
    png_parsed_state = gr.State({})

    with gr.Row():
        with gr.Column(scale=1):
            with gr.Tabs() as main_tabs:
                with gr.Tab("Видео", id=0):
                    video_input = gr.Video(label="Видеофайл", height=190)
                    frame_interval_sec = gr.Number(label="Интервал кадров (сек)", value=5.0, minimum=0.1, step=0.5)
                with gr.Tab("Изображение", id=1):
                    image_input = gr.Image(
                        type="pil", label="Входное изображение (-r)", height=190,
                        sources=["upload", "clipboard"],
                    )
                    gr.Markdown("<small>Перетащите файл на область или нажмите `Ctrl+V` для вставки из буфера</small>")
                    source_file_path = gr.Textbox(label="Путь к файлу на диске (опционально)", placeholder="/path/to/image.jpg")
                with gr.Tab("PNG Info", id=2):
                    png_info_image = gr.Image(type="pil", label="PNG Info", height=190, sources=["upload", "clipboard"])
                    gr.Markdown("<small>Перетащите PNG или нажмите `Ctrl+V` для чтения параметров</small>")
                    png_info_text = gr.Textbox(label="Параметры из PNG", lines=5, interactive=False)
                    with gr.Row():
                        send_to_img_btn = gr.Button("Отправить в Изображение", size="sm")
                        send_to_vid_btn = gr.Button("Отправить в Видео", size="sm")

            prompt_input = gr.Textbox(
                label="Промпт (-p)", lines=3,
                value="make the girl in the image stand, keep the style unchanged",
            )
            negative_prompt_input = gr.Textbox(
                label="Негативный промпт (-n)", lines=2,
                placeholder="Например: blurry, distorted anatomy, extra fingers...",
            )
            output_dir_override = gr.Textbox(
                label="Папка сохранения (по умолчанию: папка скрипта / <имя_видео>)", placeholder=""
            )
            with gr.Row():
                max_mp = gr.Number(label="Макс. МП", value=DEFAULT_MAX_MP, step=0.1)
                max_side = gr.Number(label="Макс. сторона (px)", value=DEFAULT_MAX_SIDE, step=64)
                seed = gr.Number(label="Seed (-1 = рандом)", value=DEFAULT_SEED, step=1)
            with gr.Row():
                cfg_scale = gr.Slider(label="CFG", minimum=0.5, maximum=8.0, step=0.1, value=DEFAULT_CFG)
                steps = gr.Slider(label="Steps", minimum=1, maximum=30, step=1, value=DEFAULT_STEPS)
                sampling_method = gr.Dropdown(
                    label="Sampler", choices=["euler", "heun", "dpm2", "dpm++2s_a", "dpm++2m", "lcm"], value=DEFAULT_SAMPLER
                )
            with gr.Row():
                offload_to_cpu = gr.Checkbox(label="--offload-to-cpu", value=DEFAULT_OFFLOAD_TO_CPU)
                vae_tiling = gr.Checkbox(label="--vae-tiling", value=DEFAULT_VAE_TILING)
            with gr.Accordion("Пути к моделям и бинарнику", open=False):
                sd_cli_path = gr.Textbox(label="sd-cli", value=DEFAULT_SD_CLI)
                diffusion_model = gr.Textbox(label="--diffusion-model", value=DEFAULT_DIFFUSION)
                qwen2vl_model = gr.Textbox(label="--qwen2vl", value=DEFAULT_QWEN2VL)
                mmproj_model = gr.Textbox(label="--qwen2vl_vision", value=DEFAULT_MMPROJ)
                vae_model = gr.Textbox(label="--vae", value=DEFAULT_VAE)
            run_btn = gr.Button("Запустить", variant="primary")

        with gr.Column(scale=1):
            result_image = gr.Image(type="pil", label="Результат", height=360)
            saved_path_box = gr.Textbox(label="Последний сохранённый файл", interactive=False)

    png_info_image.change(
        fn=on_png_info_change, inputs=[png_info_image], outputs=[png_info_text, png_parsed_state]
    )
    send_targets = [
        prompt_input, negative_prompt_input, max_mp, max_side, seed, cfg_scale, steps,
        sampling_method, image_input, video_input, main_tabs,
    ]
    send_inputs = [
        png_parsed_state, png_info_image, prompt_input, negative_prompt_input,
        max_mp, max_side, seed, cfg_scale, steps, sampling_method, image_input, video_input,
    ]
    send_to_img_btn.click(
        fn=lambda *args: send_params_to_target(*args, target_mode="image"),
        inputs=send_inputs, outputs=send_targets,
    )
    send_to_vid_btn.click(
        fn=lambda *args: send_params_to_target(*args, target_mode="video"),
        inputs=send_inputs, outputs=send_targets,
    )
    run_btn.click(
        fn=run_generation,
        inputs=[
            video_input, frame_interval_sec, image_input, source_file_path, output_dir_override,
            prompt_input, negative_prompt_input, max_mp, max_side, cfg_scale, steps,
            sampling_method, seed, offload_to_cpu, vae_tiling, sd_cli_path,
            diffusion_model, qwen2vl_model, mmproj_model, vae_model,
        ],
        outputs=[result_image, saved_path_box],
    )


def _bot_generate_adapter(
    img: Image.Image,
    src_path: Path | None,
    prompt_text: str,
    negative_prompt_text: str = "",
) -> tuple[Image.Image, Path]:
    return generate_single_image_sync(
        img_obj=img,
        explicit_path=src_path,
        prompt=prompt_text,
        negative_prompt=negative_prompt_text,
        max_mp=DEFAULT_MAX_MP,
        max_side=DEFAULT_MAX_SIDE,
        cfg_scale=DEFAULT_CFG,
        steps=DEFAULT_STEPS,
        sampling_method=DEFAULT_SAMPLER,
        seed=DEFAULT_SEED,
        offload_to_cpu=DEFAULT_OFFLOAD_TO_CPU,
        vae_tiling=DEFAULT_VAE_TILING,
        sd_cli_path=DEFAULT_SD_CLI,
        diffusion_model=DEFAULT_DIFFUSION,
        qwen2vl_model=DEFAULT_QWEN2VL,
        mmproj_model=DEFAULT_MMPROJ,
        vae_model=DEFAULT_VAE,
    )


def _bot_describe_adapter(img: Image.Image, user_instruction: str = "") -> str:
    # Deliberately do not unload llama-server here: the vision model is the
    # endpoint being called. Generation still invokes unload_llama_server().
    return describe_image_with_vision(img, user_instruction)


if __name__ == "__main__":
    server_port = SERVER_PORT
    public_url = start_ngrok_tunnel(server_port, ENV_CONFIG)
    bot_runner = start_telegram_bot(ENV_CONFIG, TMP_DIR, _bot_generate_adapter, _bot_describe_adapter)
    try:
        demo.queue().launch(server_name="127.0.0.1", server_port=server_port)
    finally:
        if bot_runner is not None:
            bot_runner.stop()
        stop_ngrok_tunnel(public_url)
