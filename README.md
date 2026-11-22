# Qwen-Image-Edit WebUI (`sd-cli`)

A local Gradio web interface and Telegram bot wrapper around `sd-cli` (`stable-diffusion.cpp`) for Qwen Image Edit workflows, featuring frame-by-frame video extraction, embedded PNG generation metadata (including compressed original source files), a `PNG Info` round-trip tab, and optional `pyngrok` tunneling.

## Features

- **Image & Video Editing via `sd-cli`**:
  - Edit single images (via upload, drag-and-drop, clipboard paste `Ctrl+V`, or local path).
  - Extract video frames at a configurable interval (`ffmpeg`, default: every `5.0` seconds) and process each frame sequentially with the same prompt.
  - Outputs are saved under the script directory by default (`<BASE_DIR>` for images, `<BASE_DIR>/<video_name>` for videos).
- **Embedded PNG Metadata & Source Recovery**:
  - Writes generation parameters (`prompt`, `steps`, `cfg_scale`, `sampling_method`, `seed`, `model`, `max_mp`, `max_side`) into PNG `tEXt` chunks (`parameters` and `qwen_edit_meta`).
  - Optionally packs the source file (`zlib` + Base64) inside `qwen_edit_meta` so it can be restored later.
  - **`PNG Info` Tab**: Inspect metadata from a PNG and send parameters + restored source back to either the **Image** or **Video** tab.
- **Optional Telegram Bot (`tg_bot.py`)**:
  - Photo without caption: stores the image as the active reference.
  - Photo with caption: stores the image and immediately runs `sd-cli` using the caption as the prompt.
  - Text message: runs `sd-cli` on the last stored image using the text as the prompt.
  - Ignores commands and incoming messages while a generation is in progress.
- **Optional `pyngrok` Tunnel (`tunnel_ngrok.py`)**:
  - Exposes the local Gradio port using `NGROK_TOKEN` and optional `NGROK_STATIC_DOMAIN` / `STATIC_URL`, controlled via environment flags.
- **`llama-server` Unload Hook**:
  - Calls `POST /unload` on `LLAMA_UNLOAD_URL` before running `sd-cli` (ignoring connection errors if not running).

## Project Structure

```text
.
├── webui.py          # Main Gradio app, sd-cli runner, PNG metadata handling
├── tg_bot.py         # Optional Telegram bot runner
├── tunnel_ngrok.py   # Optional pyngrok tunnel manager
├── .env_example      # Example environment configuration
└── README.md
