
from __future__ import annotations

import copy

import gradio as gr

from .constructor_state import (
    default_builder_state,
    normalize_state,
    update_block,
    add_block,
    remove_block,
    select_preset,
    save_preset,
    delete_preset,
    load_presets_from_disk,
    export_builder_json,
    import_builder_json,
    image_to_base64,
    base64_to_image,
)

from .constructor_ai import describe_image_into_empty_blocks


def _update_field(state, block_id, field, value):
    return update_block(
        state,
        block_id,
        **{field: value},
    )


def _save_and_render(
    block_name,
    preset_name,
    prompt,
    sample,
    state,
    block_id,
):
    updated = save_preset(
        state,
        block_id,
        block_name,
        preset_name,
        prompt,
        sample,
    )

    # Дополнительно перечитываем библиотеку с диска.
    updated = load_presets_from_disk(updated)

    return updated, updated


def _select_and_render(value, state, block_id):
    # select_preset самостоятельно перечитывает библиотеку с диска.
    updated = select_preset(
        state,
        block_id,
        value,
    )

    return updated, updated


def _delete_and_render(value, state, block_id):
    updated = delete_preset(
        state,
        block_id,
        value,
    )

    return updated, updated


def _add_and_render(state):
    updated = add_block(state)

    # Новая часть начинает с пустого списка пресетов.
    updated = load_presets_from_disk(updated)

    return updated, updated


def _remove_and_render(state, block_id):
    updated = remove_block(
        state,
        block_id,
    )

    return updated, updated


def _import_and_render(filename):
    updated = import_builder_json(filename)

    # Импортированный JSON может содержать собственные пресеты.
    # Не записываем их автоматически в общую библиотеку на диске.
    return updated, updated


def _describe_and_render(image, state):
    updated = describe_image_into_empty_blocks(
        image,
        state,
    )

    return updated, updated

def _initial_constructor_state():
    """Загружает актуальную библиотеку пресетов при открытии страницы."""
    return load_presets_from_disk(default_builder_state())

def create_constructor_tab() -> dict:
    # Callable будет вызван Gradio при инициализации состояния
    # новой пользовательской сессии, в том числе после перезагрузки страницы.
    builder_state = gr.State(
        value=_initial_constructor_state
    )

    render_state = gr.State(
        value=_initial_constructor_state
    )

    gr.Markdown("### Исходное изображение")

    source_image = gr.Image(
        type="pil",
        label="Исходное изображение",
        height=300,
        sources=["upload", "clipboard"],
    )

    gr.Markdown("### Части промпта")

    @gr.render(inputs=render_state)
    def render_blocks(state):
        state = normalize_state(state)

        for block in state["blocks"]:
            bid = block["id"]

            with gr.Accordion(
                label=block["name"],
                open=True,
                key=f"accordion_{bid}",
            ):
                name_input = gr.Textbox(
                    label="Название части",
                    value=block["name"],
                    interactive=True,
                    key=f"name_{bid}",
                )

                prompt_input = gr.Textbox(
                    label="Текст промпта",
                    value=block["prompt"],
                    lines=3,
                    placeholder="Необязательная часть промпта...",
                    interactive=True,
                    key=f"prompt_{bid}",
                )

                with gr.Row():
                    preset_select = gr.Dropdown(
                        label="Сохранённые пресеты",
                        choices=[
                            "—",
                            *[
                                preset["name"]
                                for preset in block["presets"]
                            ],
                        ],
                        value=(
                            block["selected_preset"]
                            if block["selected_preset"]
                            else "—"
                        ),
                        interactive=True,
                        scale=2,
                        key=f"preset_{bid}",
                    )

                    preset_name = gr.Textbox(
                        label="Название пресета",
                        placeholder="Например: Blonde girl",
                        interactive=True,
                        scale=2,
                        key=f"preset_name_{bid}",
                    )

                sample_image = gr.Image(
                    type="pil",
                    value=base64_to_image(
                        block["sample_b64"]
                    ),
                    label="Образец изображения",
                    height=160,
                    sources=["upload", "clipboard"],
                    key=f"sample_{bid}",
                )

                with gr.Row():
                    save_button = gr.Button(
                        "Сохранить пресет",
                        variant="primary",
                        size="sm",
                        key=f"save_{bid}",
                    )

                    delete_button = gr.Button(
                        "Удалить пресет",
                        size="sm",
                        key=f"delete_{bid}",
                    )

                    remove_button = gr.Button(
                        "Удалить часть",
                        variant="stop",
                        size="sm",
                        key=f"remove_{bid}",
                    )

                # Изменения полей сохраняются в состоянии текущей сессии.
                # Сама библиотека пресетов записывается на диск
                # только по кнопке "Сохранить пресет".

                name_input.input(
                    fn=lambda value, state, block_id=bid:
                        _update_field(
                            state,
                            block_id,
                            "name",
                            value,
                        ),
                    inputs=[
                        name_input,
                        builder_state,
                    ],
                    outputs=builder_state,
                    queue=False,
                )

                prompt_input.input(
                    fn=lambda value, state, block_id=bid:
                        _update_field(
                            state,
                            block_id,
                            "prompt",
                            value,
                        ),
                    inputs=[
                        prompt_input,
                        builder_state,
                    ],
                    outputs=builder_state,
                    queue=False,
                )

                sample_image.change(
                    fn=lambda image, state, block_id=bid:
                        _update_field(
                            state,
                            block_id,
                            "sample_b64",
                            image_to_base64(image),
                        ),
                    inputs=[
                        sample_image,
                        builder_state,
                    ],
                    outputs=builder_state,
                )

                preset_select.change(
                    fn=lambda value, state, block_id=bid:
                        _select_and_render(
                            value,
                            state,
                            block_id,
                        ),
                    inputs=[
                        preset_select,
                        builder_state,
                    ],
                    outputs=[
                        builder_state,
                        render_state,
                    ],
                )

                save_button.click(
                    fn=lambda block_name, name, prompt, sample, state, block_id=bid:
                        _save_and_render(
                            block_name,
                            name,
                            prompt,
                            sample,
                            state,
                            block_id,
                        ),
                    inputs=[
                        name_input,
                        preset_name,
                        prompt_input,
                        sample_image,
                        builder_state,
                    ],
                    outputs=[
                        builder_state,
                        render_state,
                    ],
                )

                delete_button.click(
                    fn=lambda name, state, block_id=bid:
                        _delete_and_render(
                            name,
                            state,
                            block_id,
                        ),
                    inputs=[
                        preset_select,
                        builder_state,
                    ],
                    outputs=[
                        builder_state,
                        render_state,
                    ],
                )

                remove_button.click(
                    fn=lambda state, block_id=bid:
                        _remove_and_render(
                            state,
                            block_id,
                        ),
                    inputs=builder_state,
                    outputs=[
                        builder_state,
                        render_state,
                    ],
                )

    with gr.Row():
        add_button = gr.Button(
            "+ Добавить часть промпта",
            variant="primary",
        )

    add_button.click(
        fn=_add_and_render,
        inputs=builder_state,
        outputs=[
            builder_state,
            render_state,
        ],
    )

    gr.Markdown("### Автоматическое заполнение частей")

    gr.Markdown(
        "AI анализирует исходное изображение и заново заполняет "
        "все части конструктора, включая уже заполненные поля. "
        "Сохранённые пресеты и их образцы при этом не изменяются."
    )

    describe_button = gr.Button(
        "Перезаполнить все части по изображению через AI",
        variant="secondary",
    )

    describe_button.click(
        fn=_describe_and_render,
        inputs=[
            source_image,
            builder_state,
        ],
        outputs=[
            builder_state,
            render_state,
        ],
    )

    gr.Markdown("### Сохранение и загрузка конструктора")

    with gr.Row():
        json_upload = gr.File(
            label="JSON-файл",
            file_types=[".json"],
            type="filepath",
            scale=3,
        )

        load_json_button = gr.Button(
            "Загрузить",
            scale=1,
        )

        export_button = gr.Button(
            "Экспорт",
            variant="primary",
            scale=1,
        )

    json_download = gr.File(
        label="Экспортированный JSON",
        interactive=False,
    )

    load_json_button.click(
        fn=_import_and_render,
        inputs=json_upload,
        outputs=[
            builder_state,
            render_state,
        ],
    )

    export_button.click(
        fn=export_builder_json,
        inputs=builder_state,
        outputs=json_download,
    )

    gr.Markdown("### Параметры конструктора")

    use_ai = gr.Checkbox(
        label="Дополнительно обработать собранный промпт через AI",
        value=False,
    )

    return {
        "state": builder_state,
        "render_state": render_state,
        "source_image": source_image,
        "use_ai": use_ai,
        "describe_button": describe_button,
    }
