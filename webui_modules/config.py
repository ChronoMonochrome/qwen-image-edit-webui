
from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
TMP_DIR = BASE_DIR / "_webui_tmp"
TMP_DIR.mkdir(parents=True, exist_ok=True)


def parse_bool(val: str | bool | None, default: bool = False) -> bool:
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
    """Загружает .env, не перезаписывая переменные окружения ОС."""
    loaded: dict[str, str] = {}

    if dotenv_path.is_file():
        for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()

            if not line or line.startswith("#") or "=" not in line:
                continue

            key, value = line.split("=", 1)
            key, value = key.strip(), value.strip()

            if (
                len(value) >= 2
                and value[0] == value[-1]
                and value[0] in {"'", '"'}
            ):
                value = value[1:-1]

            loaded[key] = value
            os.environ.setdefault(key, value)

    merged = dict(loaded)
    merged.update(os.environ)

    return merged


def resolve_path_from_env(
    env_map: dict[str, str],
    key: str,
    default_rel: str,
) -> str:
    raw = (env_map.get(key) or "").strip()

    path = (
        Path(raw).expanduser()
        if raw
        else BASE_DIR / default_rel
    )

    if not path.is_absolute():
        path = (BASE_DIR / path).resolve()

    return str(path)


ENV_CONFIG = load_dotenv_file(BASE_DIR / ".env")

DEFAULT_SD_CLI = resolve_path_from_env(
    ENV_CONFIG,
    "SD_CLI_PATH",
    "../stable-diffusion.cpp/build/bin/sd-cli",
)

DEFAULT_DIFFUSION = resolve_path_from_env(
    ENV_CONFIG,
    "DIFFUSION_MODEL",
    "qwen-edit-rapid/qwen-rapid-nsfw-v9.0-Q4_K_M.gguf",
)

DEFAULT_QWEN2VL = resolve_path_from_env(
    ENV_CONFIG,
    "QWEN2VL_MODEL",
    "qwen-edit-rapid/Qwen2.5-VL-7B-Instruct-abliterated.Q4_K_M.gguf",
)

DEFAULT_MMPROJ = resolve_path_from_env(
    ENV_CONFIG,
    "MMPROJ_MODEL",
    "qwen-edit-rapid/Qwen2.5-VL-7B-Instruct-abliterated.mmproj-f16.gguf",
)

DEFAULT_VAE = resolve_path_from_env(
    ENV_CONFIG,
    "VAE_MODEL",
    "qwen-edit-rapid/pig_qwen_image_vae_fp32-f16.gguf",
)

DEFAULT_MAX_MP = float(
    (ENV_CONFIG.get("DEFAULT_MAX_MP") or "1.33").strip()
)

DEFAULT_MAX_SIDE = int(
    float((ENV_CONFIG.get("DEFAULT_MAX_SIDE") or "1333").strip())
)

DEFAULT_STEPS = int(
    float((ENV_CONFIG.get("DEFAULT_STEPS") or "6").strip())
)

DEFAULT_CFG = float(
    (ENV_CONFIG.get("DEFAULT_CFG") or "1.0").strip()
)

DEFAULT_SAMPLER = (
    ENV_CONFIG.get("DEFAULT_SAMPLER") or "euler"
).strip()

DEFAULT_SEED = int(
    float((ENV_CONFIG.get("DEFAULT_SEED") or "-1").strip())
)

DEFAULT_OFFLOAD_TO_CPU = parse_bool(
    ENV_CONFIG.get("DEFAULT_OFFLOAD_TO_CPU"),
    True,
)

DEFAULT_VAE_TILING = parse_bool(
    ENV_CONFIG.get("DEFAULT_VAE_TILING"),
    True,
)

SERVER_PORT = int(
    float((ENV_CONFIG.get("SERVER_PORT") or "7860").strip())
)

LLAMA_UNLOAD_URL = (
    ENV_CONFIG.get("LLAMA_UNLOAD_URL")
    or "http://127.0.0.1:8080/unload"
).strip()

# ------------------------------------------------------------
# LOCAL VISION API
# ------------------------------------------------------------

VISION_API_URL = (
    ENV_CONFIG.get("VISION_API_URL") or ""
).strip()

VISION_API_KEY = (
    ENV_CONFIG.get("VISION_API_KEY") or ""
).strip()

VISION_API_MODEL = (
    ENV_CONFIG.get("VISION_API_MODEL") or ""
).strip()

VISION_API_TIMEOUT = float(
    (ENV_CONFIG.get("VISION_API_TIMEOUT") or "1800").strip()
)

# ------------------------------------------------------------
# GROQ API
# ------------------------------------------------------------

GROQ_API_KEY = (
    ENV_CONFIG.get("GROQ_API_KEY") or ""
).strip()

GROQ_API_URL = (
    ENV_CONFIG.get("GROQ_API_URL")
    or "https://api.groq.com/openai/v1/chat/completions"
).strip()

GROQ_API_MODEL = (
    ENV_CONFIG.get("GROQ_API_MODEL")
    or "qwen/qwen3.8-27b"
).strip()

# Постоянная библиотека пресетов конструктора.
CONSTRUCTOR_PRESETS_FILE = Path(
    resolve_path_from_env(
        ENV_CONFIG,
        "CONSTRUCTOR_PRESETS_FILE",
        "constructor_presets.json",
    )
)

CONSTRUCTOR_PRESETS_FILE.parent.mkdir(
    parents=True,
    exist_ok=True,
)
