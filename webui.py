#!/usr/bin/env python3
from __future__ import annotations

import logging

import os

os.environ.setdefault("GRADIO_TEMP_DIR", "/app/gradio_tmp")
os.makedirs("/app/gradio_tmp", exist_ok=True)

from tg_bot import start_telegram_bot
from tunnel_ngrok import start_ngrok_tunnel, stop_ngrok_tunnel
from webui_modules.config import ENV_CONFIG, SERVER_PORT, TMP_DIR
from webui_modules.generation import generate_single_image_sync
from webui_modules.ui import create_ui
from webui_modules.vision import describe_image_with_vision

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def _bot_generate_adapter(img, src_path, prompt_text, negative_prompt_text=""):
    return generate_single_image_sync(
        img_obj=img,
        explicit_path=src_path,
        prompt=prompt_text,
        negative_prompt=negative_prompt_text,
    )


def _bot_describe_adapter(img, user_instruction=""):
    # Не выгружаем llama-server: он является Vision API endpoint.
    return describe_image_with_vision(img, user_instruction)


def main() -> None:
    public_url = start_ngrok_tunnel(SERVER_PORT, ENV_CONFIG)
    bot_runner = start_telegram_bot(ENV_CONFIG, TMP_DIR, _bot_generate_adapter, _bot_describe_adapter)
    demo = create_ui()
    try:
        demo.queue().launch(server_name="127.0.0.1", server_port=SERVER_PORT)
    finally:
        if bot_runner is not None:
            bot_runner.stop()
        stop_ngrok_tunnel(public_url)


if __name__ == "__main__":
    main()
