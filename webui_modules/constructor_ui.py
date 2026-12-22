
from __future__ import annotations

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

from .constructor_ai import (
    describe_image_into_empty_blocks,
    describe_preset_image,
    rewrite_prompt_with_image,
    refine_prompt_with_ai,
)


# ============================================================
# STATE HELPERS
# ============================================================

def _update_field(state, block_id, field, value):
    return update_block(
        state,
        block_id,
        **{field: value},
    )


def _get_block(state, block_id):
    state = normalize_state(state)

    for block in state["blocks"]:
        if block["id"] == block_id:
            return block

    raise ValueError(f"Блок конструктора не найден: {block_id}")


def _get_preset_choices(block):
    return [
        "—",
        *[
            preset["name"]
            for preset in block["presets"]
        ],
    ]


def _save_preset_without_render(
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

    updated = load_presets_from_disk(updated)
    block = _get_block(updated, block_id)

    return (
        updated,
        gr.update(
            choices=_get_preset_choices(block),
            value=block["selected_preset"] or "—",
        ),
    )


def _delete_preset_without_render(
    preset_name,
    state,
    block_id,
):
    updated = delete_preset(
        state,
        block_id,
        preset_name,
    )

    block = _get_block(updated, block_id)

    return (
        updated,
        gr.update(
            choices=_get_preset_choices(block),
            value=block["selected_preset"] or "—",
        ),
    )


def _select_preset_without_render(
    value,
    state,
    block_id,
):
    """
    Применяет пресет без обновления render_state.

    Благодаря этому Gradio не пересоздаёт блоки,
    и открытый Accordion остаётся раскрытым.
    """

    updated = select_preset(
        state,
        block_id,
        value,
    )

    block = _get_block(updated, block_id)

    return (
        updated,
        block["prompt"],
        base64_to_image(block["sample_b64"]),
        block["selected_preset"] or "",
    )


def _add_and_render(state):
    updated = add_block(state)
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

    return updated, updated


# ============================================================
# IMAGE SELECTION
# ============================================================

def _choose_block_image(
    sample_image,
    source_image,
    image_source,
):
    """
    Режимы отправки изображения:

    block:
        Образец текущего блока.
        Если отсутствует, используется исходное изображение.

    source:
        Только исходное изображение конструктора.

    none:
        Изображение не отправляется.
    """

    if image_source == "none":
        return None

    if image_source == "source":
        return source_image

    # Режим block является режимом по умолчанию.
    # При отсутствии образца используем исходное изображение.
    if sample_image is not None:
        return sample_image

    return source_image


def _rewrite_prompt(
    sample_image,
    source_image,
    image_source,
    block_name,
    prompt,
    provider,
):
    """
    Общая логика переписывания промпта.
    """

    prompt = prompt or ""

    if image_source == "none":
        if not prompt.strip():
            gr.Warning(
                "Для переписывания без изображения "
                "необходимо заполнить текст промпта."
            )
            return None

        return refine_prompt_with_ai(
            prompt,
            provider=provider,
        )

    image = _choose_block_image(
        sample_image,
        source_image,
        image_source,
    )

    if image is None:
        if image_source == "source":
            gr.Warning(
                "Исходное изображение конструктора не загружено."
            )
        else:
            gr.Warning(
                "Нет образца изображения в блоке и не загружено "
                "исходное изображение конструктора."
            )

        return None

    # Передаём выбранное PIL-изображение непосредственно
    # в функцию мультимодального переписывания.
    return rewrite_prompt_with_image(
        image=image,
        prompt=prompt,
        block_name=block_name,
        provider=provider,
    )


# ============================================================
# AI HELPERS
# ============================================================

def _describe_and_render(image, state, provider):
    updated = describe_image_into_empty_blocks(
        image,
        state,
        provider=provider,
    )

    return updated, updated


def _describe_block(
    image,
    source_image,
    block_name,
    current_prompt,
    use_current_prompt,
    provider,
    state,
    block_id,
):
    description = describe_preset_image(
        image=image,
        source_image=source_image,
        block_name=block_name,
        current_prompt=current_prompt,
        use_current_prompt=use_current_prompt,
        provider=provider,
    )

    updated = update_block(
        state,
        block_id,
        prompt=description,
    )

    return updated, description



def _rewrite_prompt_notification(
    sample_image,
    source_image,
    image_source,
    block_name,
    prompt,
    provider,
):
    rewritten = _rewrite_prompt(
        sample_image,
        source_image,
        image_source,
        block_name,
        prompt,
        provider,
    )

    if rewritten is None:
        return

    gr.Info(
        "Результат обработки промпта:\n\n" + rewritten
    )


def _rewrite_prompt_and_replace(
    sample_image,
    source_image,
    image_source,
    block_name,
    prompt,
    provider,
    state,
    block_id,
):
    rewritten = _rewrite_prompt(
        sample_image,
        source_image,
        image_source,
        block_name,
        prompt,
        provider,
    )

    if rewritten is None:
        return state, prompt

    updated = update_block(
        state,
        block_id,
        prompt=rewritten,
    )

    gr.Info("Промпт переписан и заменён.")

    return updated, rewritten


# ============================================================
# INITIAL STATE
# ============================================================

def _initial_constructor_state():
    """Загружает актуальную библиотеку пресетов при открытии страницы."""
    return load_presets_from_disk(default_builder_state())


# ============================================================
# CONSTRUCTOR TAB
# ============================================================

def create_constructor_tab() -> dict:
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
        height=240,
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
                open=False,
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
                        choices=_get_preset_choices(block),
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
                        value=block["selected_preset"] or "",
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
                    height=140,
                    sources=["upload", "clipboard"],
                    key=f"sample_{bid}",
                )

                # --------------------------------------------
                # IMAGE SOURCE FOR PROMPT REWRITING
                # --------------------------------------------

                image_source = gr.Radio(
                    label="Изображение для переписывания промпта",
                    choices=[
                        ("Образец из части промпта", "block"),
                        ("Исходное изображение", "source"),
                        ("Не посылать изображение", "none"),
                    ],
                    value="block",
                    interactive=True,
                    key=f"rewrite_image_source_{bid}",
                )

                # --------------------------------------------
                # AI DESCRIPTION
                # --------------------------------------------

                with gr.Row():
                    block_ai_provider = gr.Dropdown(
                        label="AI-провайдер",
                        choices=[
                            ("Локальный URL", "local"),
                            ("Groq", "groq"),
                        ],
                        value="groq",
                        interactive=True,
                        scale=1,
                        key=f"block_ai_provider_{bid}",
                    )

                    describe_block_button = gr.Button(
                        "Описать изображение",
                        variant="secondary",
                        size="sm",
                        scale=1,
                        key=f"describe_block_{bid}",
                    )

                use_current_prompt = gr.Checkbox(
                    label=(
                        "Использовать текущий текст как инструкцию "
                        "для AI"
                    ),
                    value=False,
                    key=f"use_current_prompt_{bid}",
                )

                describe_block_button.click(
                    fn=lambda image, source, name, prompt, use_prompt,
                        provider, current_state, block_id=bid:
                        _describe_block(
                            image,
                            source,
                            name,
                            prompt,
                            use_prompt,
                            provider,
                            current_state,
                            block_id,
                        ),
                    inputs=[
                        sample_image,
                        source_image,
                        name_input,
                        prompt_input,
                        use_current_prompt,
                        block_ai_provider,
                        builder_state,
                    ],
                    outputs=[
                        builder_state,
                        prompt_input,
                    ],
                )

                # --------------------------------------------
                # PROMPT REWRITING
                # --------------------------------------------

                with gr.Row():
                    rewrite_button = gr.Button(
                        "Переписать промпт",
                        variant="secondary",
                        size="sm",
                        key=f"rewrite_prompt_{bid}",
                    )

                    rewrite_replace_button = gr.Button(
                        "Переписать промпт с заменой",
                        variant="primary",
                        size="sm",
                        key=f"rewrite_prompt_replace_{bid}",
                    )

                rewrite_button.click(
                    fn=_rewrite_prompt_notification,
                    inputs=[
                        sample_image,
                        source_image,
                        image_source,
                        name_input,
                        prompt_input,
                        block_ai_provider,
                    ],
                    outputs=None,
                )

                rewrite_replace_button.click(
                    fn=lambda sample, source, image_mode, name, prompt,
                           provider, current_state, block_id=bid:
                        _rewrite_prompt_and_replace(
                            sample,
                            source,
                            image_mode,
                            name,
                            prompt,
                            provider,
                            current_state,
                            block_id,
                        ),
                    inputs=[
                        sample_image,
                        source_image,
                        image_source,
                        name_input,
                        prompt_input,
                        block_ai_provider,
                        builder_state,
                    ],
                    outputs=[
                        builder_state,
                        prompt_input,
                    ],
                )

                # --------------------------------------------
                # PRESET MANAGEMENT
                # --------------------------------------------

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

                # --------------------------------------------
                # FIELD UPDATES
                # --------------------------------------------

                name_input.change(
                    fn=lambda value, current_state, block_id=bid:
                        _update_field(
                            current_state,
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

                prompt_input.change(
                    fn=lambda value, current_state, block_id=bid:
                        _update_field(
                            current_state,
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
                    fn=lambda image, current_state, block_id=bid:
                        _update_field(
                            current_state,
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

                # --------------------------------------------
                # PRESET SELECTION
                # --------------------------------------------

                preset_select.change(
                    fn=lambda value, current_state, block_id=bid:
                        _select_preset_without_render(
                            value,
                            current_state,
                            block_id,
                        ),
                    inputs=[
                        preset_select,
                        builder_state,
                    ],
                    outputs=[
                        builder_state,
                        prompt_input,
                        sample_image,
                        preset_name,
                    ],
                )

                # --------------------------------------------
                # SAVE PRESET
                # --------------------------------------------

                save_button.click(
                    fn=lambda block_name, name, prompt, sample,
                           current_state, block_id=bid:
                        _save_preset_without_render(
                            block_name,
                            name,
                            prompt,
                            sample,
                            current_state,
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
                        preset_select,
                    ],
                )

                # --------------------------------------------
                # DELETE PRESET
                # --------------------------------------------

                delete_button.click(
                    fn=lambda name, current_state, block_id=bid:
                        _delete_preset_without_render(
                            name,
                            current_state,
                            block_id,
                        ),
                    inputs=[
                        preset_select,
                        builder_state,
                    ],
                    outputs=[
                        builder_state,
                        preset_select,
                    ],
                )

                # --------------------------------------------
                # REMOVE BLOCK
                # --------------------------------------------

                remove_button.click(
                    fn=lambda current_state, block_id=bid:
                        _remove_and_render(
                            current_state,
                            block_id,
                        ),
                    inputs=builder_state,
                    outputs=[
                        builder_state,
                        render_state,
                    ],
                )

    # ========================================================
    # ADD BLOCK
    # ========================================================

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

    # ========================================================
    # GLOBAL IMAGE DESCRIPTION
    # ========================================================

    with gr.Accordion(
        "Автоматическое заполнение частей",
        open=False,
    ):
        gr.Markdown(
            "AI анализирует исходное изображение и заново заполняет "
            "все части конструктора, включая уже заполненные поля. "
            "Сохранённые пресеты и их образцы при этом не изменяются."
        )

        with gr.Row():
            describe_provider = gr.Dropdown(
                label="AI для анализа исходного изображения",
                choices=[
                    ("Локальный URL", "local"),
                    ("Groq", "groq"),
                ],
                value="groq",
                interactive=True,
                scale=2,
            )

            describe_button = gr.Button(
                "Перезаполнить все части через AI",
                variant="secondary",
                scale=2,
            )

        describe_button.click(
            fn=_describe_and_render,
            inputs=[
                source_image,
                builder_state,
                describe_provider,
            ],
            outputs=[
                builder_state,
                render_state,
            ],
        )

    # ========================================================
    # JSON IMPORT / EXPORT
    # ========================================================

    with gr.Accordion(
        "Сохранение и загрузка конструктора",
        open=False,
    ):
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

    # ========================================================
    # GENERATION SETTINGS
    # ========================================================

    with gr.Accordion(
        "Параметры конструктора",
        open=False,
    ):
        use_ai = gr.Checkbox(
            label="Дополнительно обработать собранный промпт через AI",
            value=False,
        )

        aspect_ratio = gr.Dropdown(
            label="Пропорции генерируемого изображения",
            choices=[
                ("Как в оригинале", "original"),
                ("1:1 — квадратное (по наибольшей стороне)", "1:1"),
                ("16:9 — 16 по большей стороне", "16:9"),
                ("9:16 — 16 по большей стороне", "9:16"),
            ],
            value="original",
            interactive=True,
        )

        prompt_ai_provider = gr.Dropdown(
            label="AI для обработки собранного промпта",
            choices=[
                ("Локальный URL", "local"),
                ("Groq", "groq"),
            ],
            value="groq",
            interactive=True,
        )

    return {
        "state": builder_state,
        "render_state": render_state,
        "source_image": source_image,
        "use_ai": use_ai,
        "prompt_ai_provider": prompt_ai_provider,
        "aspect_ratio": aspect_ratio,
        "describe_button": describe_button,
        "describe_provider": describe_provider,
    }
