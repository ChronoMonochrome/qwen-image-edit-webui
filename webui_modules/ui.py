from __future__ import annotations

import logging
import shutil
import tempfile
from pathlib import Path

import gradio as gr
from PIL import Image

from .config import (
    BASE_DIR,
    TMP_DIR,
    DEFAULT_MAX_MP,
    DEFAULT_MAX_SIDE,
    DEFAULT_STEPS,
    DEFAULT_CFG,
    DEFAULT_SAMPLER,
    DEFAULT_SEED,
    DEFAULT_OFFLOAD_TO_CPU,
    DEFAULT_VAE_TILING,
    DEFAULT_SD_CLI,
    DEFAULT_DIFFUSION,
    DEFAULT_QWEN2VL,
    DEFAULT_MMPROJ,
    DEFAULT_VAE,
)

from .callbacks import (
    on_png_info_change,
    send_params_to_target,
    send_constructor_to_target,
)
from .generation import (
    generate_single_image_sync,
    build_sd_cli_cmd,
    run_sd_cli_single,
    unload_llama_server,
)
from .image_utils import (
    encode_source_file,
    next_output_path,
    prepare_input_image,
    resolve_output_dir,
)
from .video import extract_video_frames
from .constructor import (
    create_constructor_tab,
    run_constructor_generation,
)

logger = logging.getLogger(__name__)


CUSTOM_HEAD_JS = r"""
<script>
(function() {
    if (window.__qwenImageDropPasteInstalled) return;
    window.__qwenImageDropPasteInstalled = true;

    function isVisible(el) {
        if (!el) return false;

        const r = el.getBoundingClientRect();
        const s = window.getComputedStyle(el);

        return (
            r.width > 0 &&
            r.height > 0 &&
            s.display !== "none" &&
            s.visibility !== "hidden"
        );
    }

    function findTarget(clientX, clientY) {
        const wrappers = Array.from(
            document.querySelectorAll(
                ".gr-image, [data-testid='image']"
            )
        ).filter(isVisible);

        if (
            typeof clientX === "number" &&
            typeof clientY === "number"
        ) {
            const hit = wrappers.find(w => {
                const r = w.getBoundingClientRect();

                return (
                    clientX >= r.left &&
                    clientX <= r.right &&
                    clientY >= r.top &&
                    clientY <= r.bottom
                );
            });

            if (hit) return hit;
        }

        const active = document.activeElement;

        const closest = active &&
            active.closest(".gr-image, [data-testid='image']");

        return closest && isVisible(closest)
            ? closest
            : (wrappers[0] || null);
    }

    function assign(container, files) {
        if (!container || !files || !files.length) {
            return false;
        }

        const f = Array.from(files).find(
            x => x && x.type && x.type.startsWith("image/")
        );

        const input = container.querySelector(
            "input[type='file']"
        );

        if (!f || !input) return false;

        const dt = new DataTransfer();

        dt.items.add(f);
        input.files = dt.files;

        input.dispatchEvent(
            new Event("change", {bubbles:true})
        );

        input.dispatchEvent(
            new Event("input", {bubbles:true})
        );

        return true;
    }

    document.addEventListener(
        "dragenter",
        e => {
            if (
                e.dataTransfer &&
                Array.from(e.dataTransfer.types || []).includes("Files")
            ) {
                e.preventDefault();
            }
        },
        true
    );

    document.addEventListener(
        "dragover",
        e => {
            if (
                e.dataTransfer &&
                Array.from(e.dataTransfer.types || []).includes("Files")
            ) {
                e.preventDefault();
                e.dataTransfer.dropEffect = "copy";
            }
        },
        true
    );

    document.addEventListener(
        "drop",
        e => {
            const files = e.dataTransfer &&
                e.dataTransfer.files;

            if (
                !files ||
                !Array.from(files).some(
                    f => f && f.type && f.type.startsWith("image/")
                )
            ) {
                return;
            }

            e.preventDefault();
            e.stopPropagation();

            assign(
                findTarget(e.clientX, e.clientY),
                files
            );
        },
        true
    );

    document.addEventListener(
        "paste",
        e => {
            const items = e.clipboardData &&
                e.clipboardData.items;

            if (!items) return;

            const files = [];

            for (const item of items) {
                if (
                    item.kind === "file" &&
                    item.type.startsWith("image/")
                ) {
                    const f = item.getAsFile();

                    if (f) files.push(f);
                }
            }

            if (
                files.length &&
                assign(findTarget(), files)
            ) {
                e.preventDefault();
            }
        },
        true
    );
})();
</script>
"""


CUSTOM_CSS = r"""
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


# ============================================================
# STANDARD GENERATION
# ============================================================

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
        ("sd-cli", sd_cli_path),
        ("diffusion-model", diffusion_model),
        ("qwen2vl", qwen2vl_model),
        ("qwen2vl_vision", mmproj_model),
        ("vae", vae_model),
    ]:
        if not Path(value).exists():
            raise gr.Error(
                f"Не найден путь [{label}]: {value}"
            )

    # --------------------------------------------------------
    # VIDEO
    # --------------------------------------------------------

    if video_input and str(video_input).strip():
        unload_llama_server()

        video_path = Path(
            str(video_input).strip()
        ).expanduser()

        if not video_path.is_absolute():
            video_path = (
                BASE_DIR / video_path
            ).resolve()

        if not video_path.exists():
            raise gr.Error(
                f"Видеофайл не найден: {video_path}"
            )

        target_folder = resolve_output_dir(
            output_dir_override,
            video_path.stem,
        )

        work_dir = Path(
            tempfile.mkdtemp(
                prefix="qwen_vid_",
                dir=str(TMP_DIR),
            )
        )

        try:
            progress(
                0.02,
                desc=(
                    "Извлечение кадров каждые "
                    f"{float(frame_interval_sec):g} с..."
                ),
            )

            frames = extract_video_frames(
                video_path,
                float(frame_interval_sec),
                work_dir,
            )

            if not frames:
                raise gr.Error(
                    "Не удалось извлечь кадры из видео."
                )

            total = len(frames)

            last_img: Image.Image | None = None
            last_saved = ""

            for idx, approx_sec, frame_path in frames:
                base_frac = (idx - 1) / total
                span_frac = 1.0 / total

                label = (
                    f"Кадр {idx}/{total} "
                    f"(~{approx_sec:.1f} с)"
                )

                progress(
                    base_frac,
                    desc=label,
                )

                source_blob = encode_source_file(
                    frame_path,
                    "image",
                )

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
                    prepared = prepare_input_image(
                        frame,
                        max_mp,
                        max_side,
                    )

                out_file = next_output_path(
                    target_folder,
                    clean_prompt,
                    (
                        f"f{idx:03d}-"
                        f"t{int(round(approx_sec)):04d}s"
                    ),
                )

                try:
                    cmd = build_sd_cli_cmd(
                        sd_cli_path,
                        diffusion_model,
                        qwen2vl_model,
                        mmproj_model,
                        vae_model,
                        prepared,
                        clean_prompt,
                        clean_negative,
                        cfg_scale,
                        steps_int,
                        sampling_method,
                        int(seed),
                        offload_to_cpu,
                        vae_tiling,
                        out_file,
                    )

                    last_img = run_sd_cli_single(
                        cmd,
                        out_file,
                        steps_int,
                        progress,
                        base_frac,
                        span_frac,
                        label,
                        meta_kwargs,
                    )

                    last_saved = str(out_file)

                    yield last_img, last_saved

                finally:
                    prepared.unlink(missing_ok=True)

            progress(
                1.0,
                desc=f"Готово: обработано кадров {total}/{total}",
            )

            yield last_img, last_saved

        except gr.Error:
            raise

        except Exception as exc:
            raise gr.Error(str(exc)) from exc

        finally:
            shutil.rmtree(
                work_dir,
                ignore_errors=True,
            )

        return

    # --------------------------------------------------------
    # SINGLE IMAGE
    # --------------------------------------------------------

    img_obj = image_pil
    explicit_path: Path | None = None

    if source_file_path and source_file_path.strip():
        candidate = Path(
            source_file_path.strip()
        ).expanduser()

        if not candidate.is_absolute():
            candidate = (
                BASE_DIR / candidate
            ).resolve()

        if not candidate.exists():
            raise gr.Error(
                f"Файл не найден: {candidate}"
            )

        explicit_path = candidate

        with Image.open(explicit_path) as loaded:
            img_obj = loaded.copy()

    if img_obj is None:
        raise gr.Error(
            "Загрузите видео, изображение "
            "или укажите путь к файлу."
        )

    try:
        progress(
            0.05,
            desc="Подготовка изображения...",
        )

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


# ============================================================
# TAB SELECTION
# ============================================================

def update_prompt_visibility(evt: gr.SelectData):
    visible = evt.index != 3

    return (
        gr.update(visible=visible),
        gr.update(visible=visible),
    )


# ============================================================
# MAIN UI
# ============================================================

def create_ui() -> gr.Blocks:

    with gr.Blocks(
        title="Qwen-Image-Edit Rapid",
        head=CUSTOM_HEAD_JS,
        css=CUSTOM_CSS,
    ) as demo:

        gr.Markdown(
            "### Qwen-Image-Edit Rapid (`sd-cli`)"
        )

        png_parsed_state = gr.State({})

        constructor_components = None

        with gr.Row():

            # =================================================
            # LEFT COLUMN
            # =================================================

            with gr.Column(scale=1):
                with gr.Tabs() as main_tabs:
                    # -----------------------------------------
                    # CONSTRUCTOR TAB
                    # -----------------------------------------

                    with gr.Tab(
                        "Конструктор",
                        id=3,
                    ):

                        constructor_components = (
                            create_constructor_tab()
                        )

                        constructor_run_button = gr.Button(
                            "Сгенерировать изображение",
                            variant="primary",
                            size="lg",
                        )


                    # -----------------------------------------
                    # IMAGE TAB
                    # -----------------------------------------

                    with gr.Tab(
                        "Изображение",
                        id=1,
                    ):
                        image_input = gr.Image(
                            type="pil",
                            label="Входное изображение (-r)",
                            height=190,
                            sources=[
                                "upload",
                                "clipboard",
                            ],
                        )

                        gr.Markdown(
                            "<small>Перетащите файл на область "
                            "или нажмите `Ctrl+V` для вставки "
                            "из буфера</small>"
                        )

                        source_file_path = gr.Textbox(
                            label="Путь к файлу на диске (опционально)",
                            placeholder="/path/to/image.jpg",
                        )

                    # -----------------------------------------
                    # VIDEO TAB
                    # -----------------------------------------

                    with gr.Tab(
                        "Видео",
                        id=0,
                    ):
                        video_input = gr.Video(
                            label="Видеофайл",
                            height=190,
                        )

                        frame_interval_sec = gr.Number(
                            label="Интервал кадров (сек)",
                            value=5.0,
                            minimum=0.1,
                            step=0.5,
                        )

                    # -----------------------------------------
                    # PNG INFO TAB
                    # -----------------------------------------

                    with gr.Tab(
                        "PNG Info",
                        id=2,
                    ):
                        png_info_image = gr.Image(
                            type="pil",
                            label="PNG Info",
                            height=190,
                            sources=[
                                "upload",
                                "clipboard",
                            ],
                        )

                        gr.Markdown(
                            "<small>Перетащите PNG или "
                            "нажмите `Ctrl+V` для чтения "
                            "параметров</small>"
                        )

                        png_info_text = gr.Textbox(
                            label="Параметры из PNG",
                            lines=5,
                            interactive=False,
                        )

                        with gr.Row():
                            send_to_constructor_btn = gr.Button(
                                "Отправить в конструктор",
                                variant="primary",
                                size="sm",
                            )
                            send_to_img_btn = gr.Button(
                                "Отправить в Изображение",
                                size="sm",
                            )

                            send_to_vid_btn = gr.Button(
                                "Отправить в Видео",
                                size="sm",
                            )


                # =================================================
                # COMMON SETTINGS
                # =================================================

                prompt_input = gr.Textbox(
                    label="Промпт (-p), обычный режим",
                    lines=3,
                    value=(
                        "make the girl in the image stand, "
                        "keep the style unchanged"
                    ),
                )

                negative_prompt_input = gr.Textbox(
                    label="Негативный промпт (-n)",
                    lines=2,
                    placeholder=(
                        "Например: blurry, distorted anatomy, "
                        "extra fingers..."
                    ),
                )

                output_dir_override = gr.Textbox(
                    label=(
                        "Папка сохранения "
                        "(по умолчанию: папка скрипта / <имя_видео>)"
                    ),
                    placeholder="",
                )

                with gr.Row():

                    max_mp = gr.Number(
                        label="Макс. МП",
                        value=DEFAULT_MAX_MP,
                        step=0.1,
                    )

                    max_side = gr.Number(
                        label="Макс. сторона (px)",
                        value=DEFAULT_MAX_SIDE,
                        step=64,
                    )

                    seed = gr.Number(
                        label="Seed (-1 = рандом)",
                        value=DEFAULT_SEED,
                        step=1,
                    )

                with gr.Row():

                    cfg_scale = gr.Slider(
                        label="CFG",
                        minimum=0.5,
                        maximum=8.0,
                        step=0.1,
                        value=DEFAULT_CFG,
                    )

                    steps = gr.Slider(
                        label="Steps",
                        minimum=1,
                        maximum=30,
                        step=1,
                        value=DEFAULT_STEPS,
                    )

                    sampling_method = gr.Dropdown(
                        label="Sampler",
                        choices=[
                            "euler",
                            "heun",
                            "dpm2",
                            "dpm++2s_a",
                            "dpm++2m",
                            "lcm",
                        ],
                        value=DEFAULT_SAMPLER,
                    )

                with gr.Row():

                    offload_to_cpu = gr.Checkbox(
                        label="--offload-to-cpu",
                        value=DEFAULT_OFFLOAD_TO_CPU,
                    )

                    vae_tiling = gr.Checkbox(
                        label="--vae-tiling",
                        value=DEFAULT_VAE_TILING,
                    )

                with gr.Accordion(
                    "Пути к моделям и бинарнику",
                    open=False,
                ):

                    sd_cli_path = gr.Textbox(
                        label="sd-cli",
                        value=DEFAULT_SD_CLI,
                    )

                    diffusion_model = gr.Textbox(
                        label="--diffusion-model",
                        value=DEFAULT_DIFFUSION,
                    )

                    qwen2vl_model = gr.Textbox(
                        label="--qwen2vl",
                        value=DEFAULT_QWEN2VL,
                    )

                    mmproj_model = gr.Textbox(
                        label="--qwen2vl_vision",
                        value=DEFAULT_MMPROJ,
                    )

                    vae_model = gr.Textbox(
                        label="--vae",
                        value=DEFAULT_VAE,
                    )

                run_btn = gr.Button(
                    "Запустить обычную генерацию",
                    variant="primary",
                )

            # =================================================
            # RIGHT COLUMN
            # =================================================

            with gr.Column(scale=1):

                result_image = gr.Image(
                    type="pil",
                    label="Результат",
                    height=360,
                )

                saved_path_box = gr.Textbox(
                    label="Последний сохранённый файл",
                    interactive=False,
                )

        # =====================================================
        # TAB VISIBILITY
        # =====================================================

        main_tabs.select(
            fn=update_prompt_visibility,
            outputs=[
                prompt_input,
                run_btn,
            ],
        )

        # =====================================================
        # PNG INFO
        # =====================================================

        png_info_image.change(
            fn=on_png_info_change,
            inputs=[
                png_info_image,
            ],
            outputs=[
                png_info_text,
                png_parsed_state,
            ],
        )

        # =====================================================
        # RESTORE PNG PARAMETERS
        # =====================================================

        send_targets = [
            prompt_input,
            negative_prompt_input,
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
            negative_prompt_input,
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
            fn=lambda *args: send_params_to_target(
                *args,
                target_mode="image",
            ),
            inputs=send_inputs,
            outputs=send_targets,
        )

        send_to_vid_btn.click(
            fn=lambda *args: send_params_to_target(
                *args,
                target_mode="video",
            ),
            inputs=send_inputs,
            outputs=send_targets,
        )

        send_to_constructor_btn.click(
            fn=send_constructor_to_target,
            inputs=[
                png_info_image,
                constructor_components["source_image"],
            ],
            outputs=[
                constructor_components["state"],
                constructor_components["render_state"],
                constructor_components["source_image"],
                main_tabs,
            ],
        )

        # =====================================================
        # STANDARD GENERATION
        # =====================================================

        run_btn.click(
            fn=run_generation,
            inputs=[
                video_input,
                frame_interval_sec,
                image_input,
                source_file_path,
                output_dir_override,
                prompt_input,
                negative_prompt_input,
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
            outputs=[
                result_image,
                saved_path_box,
            ],
        )

        # =====================================================
        # CONSTRUCTOR GENERATION
        # =====================================================

        constructor_run_button.click(
            fn=run_constructor_generation,
            inputs=[
                constructor_components["source_image"],
                constructor_components["state"],
                constructor_components["use_ai"],
                constructor_components["prompt_ai_provider"],
                negative_prompt_input,
                output_dir_override,
                max_mp,
                max_side,
                constructor_components["aspect_ratio"],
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
            outputs=[
                result_image,
                saved_path_box,
            ],
        )

        # Restore the browser-persisted constructor before the first dynamic render.
        demo.load(
            fn=lambda saved: saved,
            inputs=constructor_components["state"],
            outputs=constructor_components["render_state"],
            queue=False,
        )

        return demo
