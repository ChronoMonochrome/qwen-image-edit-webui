import base64
import json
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


# Base paths relative to script directory (e.g.: .../AI/qwen-image-edit)
BASE_DIR = Path(__file__).resolve().parent
TMP_DIR = BASE_DIR / "_webui_tmp"
TMP_DIR.mkdir(parents=True, exist_ok=True)


def _parse_bool(val: str | bool | None, default: bool = False) -> bool:
    if isinstance(val, bool):
        return val
    if val is None:
        return default
    s = str(val).strip().lower()
    if s in {"1", "true", "yes", "on", "y", "да"}:
        return True
    if s in {"0", "false", "no", "off", "n", "нет"}:
        return False
    return default


def load_dotenv_file(dotenv_path: Path) -> dict[str, str]:
    """
    Reads variables from .env into a dictionary and populates missing keys in os.environ.
    """
    loaded: dict[str, str] = {}
    if dotenv_path.exists() and dotenv_path.is_file():
        for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            if len(val) >= 2 and ((val[0] == '"' and val[-1] == '"') or (val[0] == "'" and val[-1] == "'")):
                val = val[1:-1]
            loaded[key] = val
            if key not in os.environ:
                os.environ[key] = val

    merged = dict(loaded)
    for k, v in os.environ.items():
        merged[k] = v
    return merged


def _resolve_path_from_env(env_map: dict[str, str], key: str, default_rel: str) -> str:
    raw = (env_map.get(key) or "").strip()
    if not raw:
        candidate = (BASE_DIR / default_rel).resolve()
        return str(candidate)
    p = Path(raw).expanduser()
    if not p.is_absolute():
        p = (BASE_DIR / p).resolve()
    return str(p)


ENV_CONFIG = load_dotenv_file(BASE_DIR / ".env")

DEFAULT_SD_CLI = _resolve_path_from_env(ENV_CONFIG, "SD_CLI_PATH", "../stable-diffusion.cpp/build/bin/sd-cli")
DEFAULT_DIFFUSION = _resolve_path_from_env(ENV_CONFIG, "DIFFUSION_MODEL", "qwen-edit-rapid/qwen-rapid-nsfw-v9.0-Q4_K_M.gguf")
DEFAULT_QWEN2VL = _resolve_path_from_env(ENV_CONFIG, "QWEN2VL_MODEL", "qwen-edit-rapid/Qwen2.5-VL-7B-Instruct-abliterated.Q4_K_M.gguf")
DEFAULT_MMPROJ = _resolve_path_from_env(ENV_CONFIG, "MMPROJ_MODEL", "qwen-edit-rapid/Qwen2.5-VL-7B-Instruct-abliterated.mmproj-f16.gguf")
DEFAULT_VAE = _resolve_path_from_env(ENV_CONFIG, "VAE_MODEL", "qwen-edit-rapid/pig_qwen_image_vae_fp32-f16.gguf")

DEFAULT_MAX_MP = float((ENV_CONFIG.get("DEFAULT_MAX_MP") or "1.33").strip())
DEFAULT_MAX_SIDE = int(float((ENV_CONFIG.get("DEFAULT_MAX_SIDE") or "1333").strip()))
DEFAULT_STEPS = int(float((ENV_CONFIG.get("DEFAULT_STEPS") or "6").strip()))
DEFAULT_CFG = float((ENV_CONFIG.get("DEFAULT_CFG") or "1.0").strip())
DEFAULT_SAMPLER = (ENV_CONFIG.get("DEFAULT_SAMPLER") or "euler").strip()
DEFAULT_SEED = int(float((ENV_CONFIG.get("DEFAULT_SEED") or "-1").strip()))
DEFAULT_OFFLOAD_TO_CPU = _parse_bool(ENV_CONFIG.get("DEFAULT_OFFLOAD_TO_CPU"), default=True)
DEFAULT_VAE_TILING = _parse_bool(ENV_CONFIG.get("DEFAULT_VAE_TILING"), default=True)
SERVER_PORT = int(float((ENV_CONFIG.get("SERVER_PORT") or "7860").strip()))

LLAMA_UNLOAD_URL = (ENV_CONFIG.get("LLAMA_UNLOAD_URL") or "http://127.0.0.1:8080/unload").strip()

TMP_DIR = BASE_DIR / "_webui_tmp"
TMP_DIR.mkdir(parents=True, exist_ok=True)


def load_dotenv_file(dotenv_path: Path) -> dict[str, str]:
    """
    Читает переменные из .env в словарь и подкладывает отсутствующие в os.environ.
    """
    loaded: dict[str, str] = {}
    if dotenv_path.exists() and dotenv_path.is_file():
        for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            if len(val) >= 2 and ((val[0] == '"' and val[-1] == '"') or (val[0] == "'" and val[-1] == "'")):
                val = val[1:-1]
            loaded[key] = val
            if key not in os.environ:
                os.environ[key] = val

    merged = dict(loaded)
    for k, v in os.environ.items():
        if k in {
            "BOT_TOKEN",
            "NGROK_TOKEN",
            "NGROK_STATIC_DOMAIN",
            "STATIC_URL",
            "ENABLE_TG_BOT",
            "TG_BOT_ENABLED",
            "BOT_ENABLED",
            "ENABLE_NGROK",
            "NGROK_ENABLED",
            "USE_NGROK",
        }:
            merged[k] = v
    return merged


ENV_CONFIG = load_dotenv_file(BASE_DIR / ".env")


# Позволяет мгновенно заменять изображение при drag-and-drop (без открытия в новой вкладке)
# и вставлять картинки из буфера обмена (Ctrl+V) в активный виджет gr.Image.
CUSTOM_HEAD_JS = """
<script>
(function() {
    if (window.__qwenImageDropPasteInstalled) return;
    window.__qwenImageDropPasteInstalled = true;

    function isVisible(el) {
        if (!el) return false;
        const rect = el.getBoundingClientRect();
        const style = window.getComputedStyle(el);
        return rect.width > 0 && rect.height > 0 && style.display !== "none" && style.visibility !== "hidden";
    }

    function findTargetImageContainer(clientX, clientY) {
        const wrappers = Array.from(document.querySelectorAll(".gr-image, [data-testid='image']"));
        const visibleWrappers = wrappers.filter(isVisible);

        if (typeof clientX === "number" && typeof clientY === "number") {
            const hit = visibleWrappers.find((w) => {
                const r = w.getBoundingClientRect();
                return clientX >= r.left && clientX <= r.right && clientY >= r.top && clientY <= r.bottom;
            });
            if (hit) return hit;
        }

        const active = document.activeElement;
        if (active) {
            const closest = active.closest(".gr-image, [data-testid='image']");
            if (closest && isVisible(closest)) return closest;
        }

        return visibleWrappers[0] || null;
    }

    function assignFilesToImageInput(container, files) {
        if (!container || !files || files.length === 0) return false;
        const imageFile = Array.from(files).find((f) => f && f.type && f.type.startsWith("image/"));
        if (!imageFile) return false;

        const fileInput = container.querySelector("input[type='file']");
        if (!fileInput) return false;

        const dt = new DataTransfer();
        dt.items.add(imageFile);
        fileInput.files = dt.files;
        fileInput.dispatchEvent(new Event("change", { bubbles: true }));
        fileInput.dispatchEvent(new Event("input", { bubbles: true }));
        return true;
    }

    document.addEventListener("dragenter", (e) => {
        if (e.dataTransfer && Array.from(e.dataTransfer.types || []).includes("Files")) {
            e.preventDefault();
        }
    }, true);

    document.addEventListener("dragover", (e) => {
        if (e.dataTransfer && Array.from(e.dataTransfer.types || []).includes("Files")) {
            e.preventDefault();
            e.dataTransfer.dropEffect = "copy";
        }
    }, true);

    document.addEventListener("drop", (e) => {
        const files = e.dataTransfer && e.dataTransfer.files;
        if (!files || files.length === 0) return;
        const hasImage = Array.from(files).some((f) => f && f.type && f.type.startsWith("image/"));
        if (!hasImage) return;

        // Предотвращаем открытие файла браузером в новой вкладке
        e.preventDefault();
        e.stopPropagation();

        const target = findTargetImageContainer(e.clientX, e.clientY);
        assignFilesToImageInput(target, files);
    }, true);

    document.addEventListener("paste", (e) => {
        const items = e.clipboardData && e.clipboardData.items;
        if (!items || items.length === 0) return;

        const pastedFiles = [];
        for (const item of items) {
            if (item.kind === "file" && item.type && item.type.startsWith("image/")) {
                const file = item.getAsFile();
                if (file) pastedFiles.push(file);
            }
        }
        if (pastedFiles.length === 0) return;

        const target = findTargetImageContainer();
        if (target && assignFilesToImageInput(target, pastedFiles)) {
            e.preventDefault();
        }
    }, true);
})();
</script>
"""


# Скрывает плавающий бейдж label поверх загруженного изображения, чтобы не перекрывать верхнюю часть кадра
CUSTOM_CSS = """
.gr-image:has(img) > label > span,
[data-testid="image"]:has(img) > label > span {
    opacity: 0;
    pointer-events: none;
    transition: opacity 0.15s ease;
}
.gr-image:has(img):hover > label > span,
[data-testid="image"]:has(img):hover > label > span {
    opacity: 0.9;
}
"""


def unload_llama_server(url: str = LLAMA_UNLOAD_URL, timeout: float = 15.0) -> None:
    try:
        resp = requests.post(url, timeout=timeout)
        resp.raise_for_status()
    except requests.RequestException:
        # Прокси/сервер может быть не запущен или уже выгружен — не блокируем генерацию
        pass


def slugify_name(text: str, max_len: int = 36, fallback: str = "edit") -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", text.strip().lower()).strip("-")
    if not slug:
        slug = fallback
    return slug[:max_len].strip("-") or fallback


def sanitize_folder_name(name: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|]+', "_", name.strip()).strip(" .")
    return cleaned or "video_output"


def next_output_path(target_dir: Path, prompt: str, extra_tag: str = "") -> Path:
    target_dir.mkdir(parents=True, exist_ok=True)
    max_idx = 0
    for item in target_dir.iterdir():
        if item.is_file() and item.suffix.lower() == ".png":
            m = re.match(r"^(\d{3,})-", item.name)
            if m:
                max_idx = max(max_idx, int(m.group(1)))
    next_num = f"{max_idx + 1:03d}"
    suffix = f"-{extra_tag}" if extra_tag else ""
    return target_dir / f"{next_num}{suffix}-{slugify_name(prompt, fallback='edit')}.png"


def prepare_input_image(
    pil_img: Image.Image,
    max_mp: float,
    max_side: int,
) -> Path:
    """
    Готовит PNG для sd-cli: EXIF-ориентация, лимит МП / стороны, выравнивание под кратность 8.
    """
    img = ImageOps.exif_transpose(pil_img).convert("RGB")
    orig_w, orig_h = img.size
    orig_mp = (orig_w * orig_h) / 1_000_000.0

    scale = 1.0
    if max_mp > 0 and orig_mp > max_mp:
        scale = min(scale, (max_mp / orig_mp) ** 0.5)
    if max_side > 0 and max(orig_w, orig_h) > max_side:
        scale = min(scale, max_side / float(max(orig_w, orig_h)))

    if scale < 1.0:
        new_w = max(64, int(round((orig_w * scale) / 8.0)) * 8)
        new_h = max(64, int(round((orig_h * scale) / 8.0)) * 8)
        img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    else:
        aligned_w = max(64, int(round(orig_w / 8.0)) * 8)
        aligned_h = max(64, int(round(orig_h / 8.0)) * 8)
        if (aligned_w, aligned_h) != (orig_w, orig_h):
            img = img.resize((aligned_w, aligned_h), Image.Resampling.LANCZOS)

    fd, tmp_name = tempfile.mkstemp(prefix="qwen_in_", suffix=".png", dir=str(TMP_DIR))
    os.close(fd)
    prepared_path = Path(tmp_name)
    img.save(prepared_path, format="PNG", optimize=False)
    return prepared_path


def encode_source_file(source_path: Path | None, source_kind: str) -> dict | None:
    """
    Читает исходный файл в байты и упаковывает в словарь для записи в PNG-метаданные.
    """
    if source_path is None or not source_path.exists() or not source_path.is_file():
        return None

    raw_bytes = source_path.read_bytes()
    compressed = zlib.compress(raw_bytes, level=6)
    use_zlib = len(compressed) < len(raw_bytes)
    payload_bytes = compressed if use_zlib else raw_bytes

    return {
        "kind": source_kind,
        "name": source_path.name,
        "compressed": use_zlib,
        "data_b64": base64.b64encode(payload_bytes).decode("ascii"),
    }


def decode_source_file(source_blob: dict | None) -> tuple[str | None, str | None]:
    """
    Восстанавливает упакованный исходный файл во временную директорию TMP_DIR.
    Возвращает (путь_к_файлу, kind).
    """
    if not isinstance(source_blob, dict):
        return None, None

    b64_str = source_blob.get("data_b64")
    if not b64_str:
        return None, None

    raw_payload = base64.b64decode(b64_str.encode("ascii"))
    if source_blob.get("compressed"):
        file_bytes = zlib.decompress(raw_payload)
    else:
        file_bytes = raw_payload

    orig_name = sanitize_folder_name(str(source_blob.get("name") or "restored_source.png"))
    ext = Path(orig_name).suffix or ".png"
    kind = str(
        source_blob.get("kind")
        or ("video" if ext.lower() in {".mp4", ".webm", ".mkv", ".mov", ".avi"} else "image")
    )

    restored_dir = Path(tempfile.mkdtemp(prefix="qwen_src_", dir=str(TMP_DIR)))
    restored_path = restored_dir / f"source{ext}"
    restored_path.write_bytes(file_bytes)
    return str(restored_path), kind


def embed_png_metadata(
    img_path: Path,
    prompt: str,
    cfg_scale: float,
    steps: int,
    sampling_method: str,
    seed: int,
    model_path: str,
    max_mp: float,
    max_side: int,
    source_blob: dict | None = None,
) -> None:
    """
    Встраивает параметры генерации и (при наличии) исходный файл в PNG-чанки (tEXt).
    """
    if not img_path.exists():
        return

    meta_obj = {
        "prompt": prompt,
        "cfg_scale": float(cfg_scale),
        "steps": int(steps),
        "sampling_method": str(sampling_method),
        "seed": int(seed),
        "model": Path(model_path).name if model_path else "",
        "max_mp": float(max_mp),
        "max_side": int(max_side),
    }
    if source_blob:
        meta_obj["source_file"] = source_blob

    a111_text = (
        f"{prompt}\n"
        f"Steps: {int(steps)}, Sampler: {sampling_method}, CFG scale: {cfg_scale}, "
        f"Seed: {int(seed)}, Model: {meta_obj['model']}, "
        f"MaxMP: {max_mp}, MaxSide: {int(max_side)}"
    )
    if source_blob and source_blob.get("name"):
        a111_text += f", Source: {source_blob['name']} ({source_blob.get('kind', 'file')})"

    with Image.open(img_path) as im:
        pnginfo = PngImagePlugin.PngInfo()
        for k, v in (im.info or {}).items():
            if isinstance(v, str) and k not in {"parameters", "qwen_edit_meta"}:
                pnginfo.add_text(k, v)
        pnginfo.add_text("parameters", a111_text)
        pnginfo.add_text("qwen_edit_meta", json.dumps(meta_obj, ensure_ascii=False))

        fd, tmp_name = tempfile.mkstemp(prefix="qwen_meta_", suffix=".png", dir=str(TMP_DIR))
        os.close(fd)
        tmp_out = Path(tmp_name)
        im.save(tmp_out, format="PNG", pnginfo=pnginfo, optimize=False)

    shutil.move(str(tmp_out), str(img_path))


def extract_png_metadata(pil_img: Image.Image | None) -> tuple[str, dict]:
    """
    Извлекает текстовое представление и распарсенный словарь параметров из PIL.Image.
    """
    if pil_img is None:
        return "", {}

    info = pil_img.info or {}
    parsed: dict = {}

    if "qwen_edit_meta" in info:
        try:
            raw_json = json.loads(info["qwen_edit_meta"])
            if isinstance(raw_json, dict):
                parsed.update(raw_json)
        except Exception:
            pass

    raw_params = info.get("parameters", "")
    if isinstance(raw_params, str) and raw_params.strip():
        lines = raw_params.strip().splitlines()
        if not parsed.get("prompt"):
            if len(lines) >= 2 and re.search(r"\bSteps:\s*\d+", lines[-1]):
                parsed["prompt"] = "\n".join(lines[:-1]).strip()
            else:
                parsed["prompt"] = raw_params.strip()

        param_line = lines[-1] if len(lines) >= 2 and re.search(r"\bSteps:\s*\d+", lines[-1]) else raw_params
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
        display_text = str(raw_params).strip()
    elif parsed:
        display_text = json.dumps(
            {k: v for k, v in parsed.items() if k != "source_file"},
            ensure_ascii=False,
            indent=2,
        )
    else:
        display_text = "Метаданные генерации в файле не найдены."

    if isinstance(parsed.get("source_file"), dict):
        src_info = parsed["source_file"]
        b64_len = len(src_info.get("data_b64") or "")
        approx_kb = (b64_len * 3 / 4) / 1024.0
        display_text += f"\nВстроенный исходник: {src_info.get('name', 'source')} (~{approx_kb:.1f} КБ)"

    return display_text, parsed


def resolve_output_dir(output_dir_override: str, video_stem: str | None = None) -> Path:
    """
    Всегда сохраняет в папку скрипта (BASE_DIR), если не задан явный путь:
    - для видео: <BASE_DIR>/<имя_видео>
    - для фото: <BASE_DIR>
    """
    if output_dir_override and output_dir_override.strip():
        custom = Path(output_dir_override.strip()).expanduser()
        if not custom.is_absolute():
            custom = (BASE_DIR / custom).resolve()
        return custom

    if video_stem:
        return BASE_DIR / sanitize_folder_name(video_stem)

    return BASE_DIR


def extract_video_frames(
    video_path: Path,
    interval_sec: float,
    work_dir: Path,
) -> list[tuple[int, float, Path]]:
    if interval_sec <= 0:
        raise ValueError("Интервал извлечения кадров должен быть больше 0 секунд.")

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("Не найден ffmpeg в PATH.")

    frames_dir = work_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    fps_value = 1.0 / float(interval_sec)
    pattern = str(frames_dir / "frame_%04d.png")

    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel", "error",
        "-i", str(video_path),
        "-vf", f"fps={fps_value:.8f}",
        pattern,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        err_msg = proc.stderr.strip() or f"код возврата {proc.returncode}"
        raise RuntimeError(f"Ошибка ffmpeg: {err_msg}")

    extracted = sorted(frames_dir.glob("frame_*.png"))
    return [(idx, (idx - 1) * float(interval_sec), fpath) for idx, fpath in enumerate(extracted, start=1)]


def parse_sd_progress(line: str, total_steps: int) -> float | None:
    """
    Пытается извлечь нормированный прогресс [0.0..1.0] текущего шага из строки вывода sd-cli.
    """
    m_step = re.search(r"(?:\bstep\s*)?(\d+)\s*/\s*(\d+)\b", line, flags=re.IGNORECASE)
    if m_step:
        cur = int(m_step.group(1))
        den = int(m_step.group(2))
        if den > 0 and 0 <= cur <= den:
            return min(1.0, max(0.0, cur / den))

    m_pct = re.search(r"(\d+(?:\.\d+)?)\s*%", line)
    if m_pct:
        pct = float(m_pct.group(1))
        if 0.0 <= pct <= 100.0:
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
    """
    Запускает sd-cli, обновляет gr.Progress (если передан), встраивает метаданные в PNG
    и возвращает изображение с сохранёнными чанками.
    """
    tail_lines: list[str] = []
    proc = subprocess.Popen(
        cmd,
        cwd=str(BASE_DIR),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for raw_line in proc.stdout:
        line = raw_line.strip()
        if not line:
            continue
        tail_lines.append(line)
        if len(tail_lines) > 15:
            tail_lines.pop(0)

        if progress is not None:
            step_frac = parse_sd_progress(line, total_steps)
            if step_frac is not None:
                overall = min(0.999, max(0.0, base_fraction + span_fraction * step_frac))
                progress(overall, desc=f"{status_prefix} — {line[:80]}")

    rc = proc.wait()
    if rc != 0 or not out_file.exists():
        err_tail = "\n".join(tail_lines[-6:])
        raise RuntimeError(f"sd-cli завершился с кодом {rc}.\n{err_tail}")

    embed_png_metadata(out_file, **meta_kwargs)
    with Image.open(out_file) as saved_im:
        return saved_im.copy()


def generate_single_image_sync(
    img_obj: Image.Image,
    explicit_path: Path | None,
    prompt: str,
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
    """
    Синхронная генерация одного изображения с записью метаданных и исходника в PNG.
    Используется как WebUI, так и Telegram-ботом.
    """
    unload_llama_server()

    clean_prompt = prompt.strip()
    if not clean_prompt:
        raise ValueError("Пустой промпт.")

    for p_label, p_val in [
        ("sd-cli", sd_cli_path),
        ("diffusion-model", diffusion_model),
        ("qwen2vl", qwen2vl_model),
        ("qwen2vl_vision", mmproj_model),
        ("vae", vae_model),
    ]:
        if not Path(p_val).exists():
            raise FileNotFoundError(f"Не найден путь [{p_label}]: {p_val}")

    steps_int = int(steps)
    raw_src_path: Path | None = explicit_path
    temp_raw_path: Path | None = None
    if raw_src_path is None:
        fd, raw_name = tempfile.mkstemp(prefix="qwen_raw_", suffix=".png", dir=str(TMP_DIR))
        os.close(fd)
        temp_raw_path = Path(raw_name)
        ImageOps.exif_transpose(img_obj).convert("RGB").save(temp_raw_path, format="PNG", optimize=False)
        raw_src_path = temp_raw_path

    source_blob = encode_source_file(raw_src_path, source_kind="image")
    meta_kwargs = {
        "prompt": clean_prompt,
        "cfg_scale": cfg_scale,
        "steps": steps_int,
        "sampling_method": sampling_method,
        "seed": int(seed),
        "model_path": diffusion_model,
        "max_mp": float(max_mp),
        "max_side": int(max_side),
        "source_blob": source_blob,
    }

    target_folder = resolve_output_dir(output_dir_override, video_stem=None)
    out_file = next_output_path(target_folder, clean_prompt)

    try:
        prepared_in = prepare_input_image(img_obj, max_mp=max_mp, max_side=max_side)
    except Exception:
        if temp_raw_path and temp_raw_path.exists():
            temp_raw_path.unlink(missing_ok=True)
        raise

    cmd = build_sd_cli_cmd(
        sd_cli_path=sd_cli_path,
        diffusion_model=diffusion_model,
        qwen2vl_model=qwen2vl_model,
        mmproj_model=mmproj_model,
        vae_model=vae_model,
        prepared_in=prepared_in,
        prompt=clean_prompt,
        cfg_scale=cfg_scale,
        steps=steps_int,
        sampling_method=sampling_method,
        seed=seed,
        offload_to_cpu=offload_to_cpu,
        vae_tiling=vae_tiling,
        out_file=out_file,
    )

    try:
        img_out = run_sd_cli_single(
            cmd=cmd,
            out_file=out_file,
            total_steps=steps_int,
            progress=progress,
            base_fraction=base_fraction,
            span_fraction=span_fraction,
            status_prefix=status_prefix,
            meta_kwargs=meta_kwargs,
        )
        return img_out, out_file
    finally:
        for p in (prepared_in, temp_raw_path):
            try:
                if p and p.exists():
                    p.unlink()
            except OSError:
                pass


def run_generation(
    video_input: str | None,
    frame_interval_sec: float,
    image_pil: Image.Image | None,
    source_file_path: str,
    output_dir_override: str,
    prompt: str,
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
    progress(0.01, desc="Выгрузка llama-server...")
    unload_llama_server()

    if not prompt or not prompt.strip():
        raise gr.Error("Введите промпт.")

    for p_label, p_val in [
        ("sd-cli", sd_cli_path),
        ("diffusion-model", diffusion_model),
        ("qwen2vl", qwen2vl_model),
        ("qwen2vl_vision", mmproj_model),
        ("vae", vae_model),
    ]:
        if not Path(p_val).exists():
            raise gr.Error(f"Не найден путь [{p_label}]: {p_val}")

    clean_prompt = prompt.strip()
    steps_int = int(steps)

    # Ветка 1: видеофайл
    if video_input and str(video_input).strip():
        video_path = Path(str(video_input).strip()).expanduser()
        if not video_path.is_absolute():
            video_path = (BASE_DIR / video_path).resolve()
        if not video_path.exists():
            raise gr.Error(f"Видеофайл не найден: {video_path}")

        target_folder = resolve_output_dir(output_dir_override, video_stem=video_path.stem)
        video_work_dir = Path(tempfile.mkdtemp(prefix="qwen_vid_", dir=str(TMP_DIR)))
        last_img: Image.Image | None = None
        last_saved: str = ""

        try:
            progress(0.02, desc=f"Извлечение кадров каждые {float(frame_interval_sec):g} с...")
            frames = extract_video_frames(video_path, float(frame_interval_sec), video_work_dir)
            if not frames:
                raise gr.Error("Не удалось извлечь кадры из видео.")

            total = len(frames)
            for idx, approx_sec, frame_path in frames:
                base_frac = (idx - 1) / total
                span_frac = 1.0 / total
                label = f"Кадр {idx}/{total} (~{approx_sec:.1f} с)"
                progress(base_frac, desc=label)

                frame_blob = encode_source_file(frame_path, source_kind="image")
                meta_kwargs = {
                    "prompt": clean_prompt,
                    "cfg_scale": cfg_scale,
                    "steps": steps_int,
                    "sampling_method": sampling_method,
                    "seed": int(seed),
                    "model_path": diffusion_model,
                    "max_mp": float(max_mp),
                    "max_side": int(max_side),
                    "source_blob": frame_blob,
                }

                with Image.open(frame_path) as raw_frame:
                    prepared_in = prepare_input_image(raw_frame, max_mp=max_mp, max_side=max_side)

                extra_tag = f"f{idx:03d}-t{int(round(approx_sec)):04d}s"
                out_file = next_output_path(target_folder, clean_prompt, extra_tag=extra_tag)

                cmd = build_sd_cli_cmd(
                    sd_cli_path=sd_cli_path,
                    diffusion_model=diffusion_model,
                    qwen2vl_model=qwen2vl_model,
                    mmproj_model=mmproj_model,
                    vae_model=vae_model,
                    prepared_in=prepared_in,
                    prompt=clean_prompt,
                    cfg_scale=cfg_scale,
                    steps=steps_int,
                    sampling_method=sampling_method,
                    seed=seed,
                    offload_to_cpu=offload_to_cpu,
                    vae_tiling=vae_tiling,
                    out_file=out_file,
                )

                try:
                    last_img = run_sd_cli_single(
                        cmd=cmd,
                        out_file=out_file,
                        total_steps=steps_int,
                        progress=progress,
                        base_fraction=base_frac,
                        span_fraction=span_frac,
                        status_prefix=label,
                        meta_kwargs=meta_kwargs,
                    )
                    last_saved = str(out_file)
                    yield last_img, last_saved
                finally:
                    try:
                        if prepared_in.exists():
                            prepared_in.unlink()
                    except OSError:
                        pass

            progress(1.0, desc=f"Готово: обработано кадров {total}/{total}")
            yield last_img, last_saved

        except gr.Error:
            raise
        except Exception as exc:
            raise gr.Error(str(exc)) from exc
        finally:
            shutil.rmtree(video_work_dir, ignore_errors=True)
        return

    # Ветка 2: одиночное изображение
    img_obj = image_pil
    explicit_path: Path | None = None
    if source_file_path and source_file_path.strip():
        cand = Path(source_file_path.strip()).expanduser()
        if not cand.is_absolute():
            cand = (BASE_DIR / cand).resolve()
        if not cand.exists():
            raise gr.Error(f"Файл не найден: {cand}")
        explicit_path = cand
        img_obj = Image.open(explicit_path)

    if img_obj is None:
        raise gr.Error("Загрузите видео, изображение или укажите путь к файлу.")

    try:
        progress(0.05, desc="Подготовка изображения...")
        img_out, out_file = generate_single_image_sync(
            img_obj=img_obj,
            explicit_path=explicit_path,
            prompt=clean_prompt,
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
        yield img_out, str(out_file)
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
    new_max_mp = float(parsed["max_mp"]) if parsed.get("max_mp") is not None else current_max_mp
    new_max_side = int(parsed["max_side"]) if parsed.get("max_side") is not None else current_max_side
    new_seed = int(parsed["seed"]) if parsed.get("seed") is not None else current_seed
    new_cfg = float(parsed["cfg_scale"]) if parsed.get("cfg_scale") is not None else current_cfg
    new_steps = int(parsed["steps"]) if parsed.get("steps") is not None else current_steps
    sampler_cand = str(parsed.get("sampling_method") or current_sampler)
    new_sampler = sampler_cand if sampler_cand in VALID_SAMPLERS else current_sampler

    restored_path, restored_kind = decode_source_file(parsed.get("source_file"))
    out_image = current_image
    out_video = current_video

    if restored_path:
        if restored_kind == "video":
            out_video = restored_path
        else:
            with Image.open(restored_path) as rim:
                out_image = rim.copy()

    if target_mode == "video":
        target_tab_index = 0
        if restored_path and restored_kind != "video":
            out_video = restored_path
    else:
        target_tab_index = 1
        if restored_path and restored_kind == "video":
            out_image = None

    return (
        new_prompt,
        new_max_mp,
        new_max_side,
        new_seed,
        new_cfg,
        new_steps,
        new_sampler,
        out_image,
        out_video,
        gr.Tabs(selected=target_tab_index),
    )


with gr.Blocks(title="Qwen-Image-Edit Rapid", head=CUSTOM_HEAD_JS, css=CUSTOM_CSS) as demo:
    gr.Markdown("### Qwen-Image-Edit Rapid (`sd-cli`)")
    png_parsed_state = gr.State({})

    with gr.Row():
        with gr.Column(scale=1):
            with gr.Tabs() as main_tabs:
                with gr.Tab("Видео", id=0):
                    video_input = gr.Video(label="Видеофайл", height=190)
                    frame_interval_sec = gr.Number(
                        label="Интервал кадров (сек)",
                        value=5.0,
                        minimum=0.1,
                        step=0.5,
                    )

                with gr.Tab("Изображение", id=1):
                    image_input = gr.Image(
                        type="pil",
                        label="Входное изображение (-r)",
                        height=190,
                        sources=["upload", "clipboard"],
                    )
                    gr.Markdown(
                        "<small>Перетащите файл на область или нажмите `Ctrl+V` для вставки из буфера</small>"
                    )
                    source_file_path = gr.Textbox(
                        label="Путь к файлу на диске (опционально)",
                        placeholder="/path/to/image.jpg",
                    )

                with gr.Tab("PNG Info", id=2):
                    png_info_image = gr.Image(
                        type="pil",
                        label="PNG Info",
                        height=190,
                        sources=["upload", "clipboard"],
                    )
                    gr.Markdown(
                        "<small>Перетащите PNG или нажмите `Ctrl+V` для чтения параметров</small>"
                    )
                    png_info_text = gr.Textbox(
                        label="Параметры из PNG",
                        lines=5,
                        interactive=False,
                    )
                    with gr.Row():
                        send_to_img_btn = gr.Button("Отправить в Изображение", size="sm")
                        send_to_vid_btn = gr.Button("Отправить в Видео", size="sm")

            prompt_input = gr.Textbox(
                label="Промпт (-p)",
                lines=2,
                value="make the girl in the image stand, keep the style unchanged",
            )
            output_dir_override = gr.Textbox(
                label="Папка сохранения (по умолчанию: папка скрипта / <имя_видео>)",
                placeholder="",
            )

            with gr.Row():
                max_mp = gr.Number(label="Макс. МП", value=DEFAULT_MAX_MP, step=0.1)
                max_side = gr.Number(label="Макс. сторона (px)", value=DEFAULT_MAX_SIDE, step=64)
                seed = gr.Number(label="Seed (-1 = рандом)", value=DEFAULT_SEED, step=1)

            with gr.Row():
                cfg_scale = gr.Slider(label="CFG", minimum=0.5, maximum=8.0, step=0.1, value=DEFAULT_CFG)
                steps = gr.Slider(label="Steps", minimum=1, maximum=30, step=1, value=DEFAULT_STEPS)
                sampling_method = gr.Dropdown(
                    label="Sampler",
                    choices=["euler", "heun", "dpm2", "dpm++2s_a", "dpm++2m", "lcm"],
                    value=DEFAULT_SAMPLER,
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
        fn=on_png_info_change,
        inputs=[png_info_image],
        outputs=[png_info_text, png_parsed_state],
    )

    send_targets = [
        prompt_input,
        max_mp,
        max_side,
        seed,
        cfg_scale,
        steps,
        sampling_method,
        image_input,
        video_input,
        main_tabs,
    ]
    send_inputs = [
        png_parsed_state,
        png_info_image,
        prompt_input,
        max_mp,
        max_side,
        seed,
        cfg_scale,
        steps,
        sampling_method,
        image_input,
        video_input,
    ]

    send_to_img_btn.click(
        fn=lambda *args: send_params_to_target(*args, target_mode="image"),
        inputs=send_inputs,
        outputs=send_targets,
    )
    send_to_vid_btn.click(
        fn=lambda *args: send_params_to_target(*args, target_mode="video"),
        inputs=send_inputs,
        outputs=send_targets,
    )

    run_btn.click(
        fn=run_generation,
        inputs=[
            video_input,
            frame_interval_sec,
            image_input,
            source_file_path,
            output_dir_override,
            prompt_input,
            max_mp,
            max_side,
            cfg_scale,
            steps,
            sampling_method,
            seed,
            offload_to_cpu,
            vae_tiling,
            sd_cli_path,
            diffusion_model,
            qwen2vl_model,
            mmproj_model,
            vae_model,
        ],
        outputs=[result_image, saved_path_box],
    )


def _bot_generate_adapter(img: Image.Image, src_path: Path | None, prompt_text: str) -> tuple[Image.Image, Path]:
    return generate_single_image_sync(
        img_obj=img,
        explicit_path=src_path,
        prompt=prompt_text,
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


if __name__ == "__main__":
    server_port = 7860
    public_url = start_ngrok_tunnel(server_port, ENV_CONFIG)
    bot_runner = start_telegram_bot(ENV_CONFIG, TMP_DIR, _bot_generate_adapter)

    try:
        demo.queue().launch(server_name="127.0.0.1", server_port=server_port)
    finally:
        if bot_runner is not None:
            bot_runner.stop()
        stop_ngrok_tunnel(public_url)
