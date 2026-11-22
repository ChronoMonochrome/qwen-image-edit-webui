from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

try:
    from pyngrok import ngrok  # type: ignore
except ImportError:  # pragma: no cover
    ngrok = None  # type: ignore


def _parse_bool(val: str | bool | None, default: bool = True) -> bool:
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


def is_tunnel_enabled(env_map: dict[str, str] | None = None) -> bool:
    """
    Возвращает True, если туннель включён свитчем и задан NGROK_TOKEN.
    """
    src = env_map if env_map is not None else {}
    raw_switch = src.get("ENABLE_NGROK") or src.get("NGROK_ENABLED") or src.get("USE_NGROK")
    enabled = _parse_bool(raw_switch, default=True)
    token = (src.get("NGROK_TOKEN") or "").strip()
    return bool(enabled and token and ngrok is not None)


def start_ngrok_tunnel(
    port: int,
    env_map: dict[str, str] | None = None,
) -> str | None:
    """
    Запускает pyngrok туннель на указанный порт, если включено и задан NGROK_TOKEN.
    Возвращает публичный URL или None.
    """
    src = env_map if env_map is not None else {}
    raw_switch = src.get("ENABLE_NGROK") or src.get("NGROK_ENABLED") or src.get("USE_NGROK")
    if not _parse_bool(raw_switch, default=True):
        logger.info("ngrok туннель отключён настройкой.")
        return None

    token = (src.get("NGROK_TOKEN") or "").strip()
    static_domain = (
        src.get("NGROK_STATIC_DOMAIN")
        or src.get("STATIC_URL")
        or ""
    ).strip()

    if not token:
        logger.info("NGROK_TOKEN не задан — запуск туннеля пропущен.")
        return None

    if ngrok is None:
        logger.warning("Пакет pyngrok не установлен — запуск туннеля пропущен.")
        return None

    try:
        ngrok.set_auth_token(token)
    except Exception as exc:
        logger.warning("Не удалось установить NGROK_TOKEN: %s", exc)

    try:
        connect_kwargs: dict[str, Any] = {}
        if static_domain:
            connect_kwargs["url"] = static_domain
        tunnel = ngrok.connect(int(port), **connect_kwargs)
        public_url = getattr(tunnel, "public_url", None) or str(tunnel)
        logger.info("ngrok туннель активен: %s -> 127.0.0.1:%s", public_url, port)
        return public_url
    except Exception as exc:
        logger.error("Ошибка запуска ngrok туннеля: %s", exc)
        return None


def stop_ngrok_tunnel(public_url: str | None = None) -> None:
    """
    Корректно закрывает туннель pyngrok.
    """
    if ngrok is None:
        return
    try:
        if public_url:
            ngrok.disconnect(public_url)
        else:
            ngrok.kill()
    except Exception:
        pass
