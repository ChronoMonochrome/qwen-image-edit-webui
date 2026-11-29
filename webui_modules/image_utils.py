from __future__ import annotations

import base64
import os
import re
import tempfile
import zlib
from pathlib import Path

from PIL import Image, ImageOps

from .config import TMP_DIR, BASE_DIR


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


def resolve_output_dir(output_dir_override: str, video_stem: str | None = None) -> Path:
    if output_dir_override and output_dir_override.strip():
        path = Path(output_dir_override.strip()).expanduser()
        return path if path.is_absolute() else (BASE_DIR / path).resolve()
    return BASE_DIR / sanitize_folder_name(video_stem) if video_stem else BASE_DIR
