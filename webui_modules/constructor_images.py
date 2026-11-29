from __future__ import annotations
import json, os, tempfile
from pathlib import Path
from PIL import Image, ImageOps, PngImagePlugin
from .config import TMP_DIR
from .constructor_state import normalize_state, base64_to_image

def _fit_reference(
    reference: Image.Image,
    max_width: int,
    max_height: int,
) -> Image.Image:
    """
    Маленькие изображения не увеличиваем.

    Если изображение больше исходника по ширине или высоте,
    пропорционально уменьшаем его, чтобы оно помещалось.
    """

    reference = ImageOps.exif_transpose(
        reference
    ).convert("RGB")

    width, height = reference.size

    scale = min(
        1.0,
        max_width / width,
        max_height / height,
    )

    if scale < 1.0:
        new_size = (
            max(1, round(width * scale)),
            max(1, round(height * scale)),
        )

        reference = reference.resize(
            new_size,
            Image.Resampling.LANCZOS,
        )

    return reference


def compose_reference_image(
    source: Image.Image,
    state: dict,
) -> tuple[Image.Image, float]:
    """
    Расположение:

    +------------------+---------+
    |                  | Ref 1   |
    |                  +---------+
    |  SOURCE IMAGE    | Ref 2   |
    |                  +---------+
    |                  |         |
    |                  | Ref 3   |
    |                  |         |
    +------------------+---------+

    Если следующий образец не помещается по высоте,
    он переходит в следующую колонку справа.

    Маленькие образцы не растягиваются.
    """

    source = ImageOps.exif_transpose(
        source
    ).convert("RGB")

    source_width, source_height = source.size

    references = []

    for block in normalize_state(state)["blocks"]:
        sample = base64_to_image(
            block.get("sample_b64")
        )

        if sample is not None:
            references.append(
                _fit_reference(
                    sample,
                    source_width,
                    source_height,
                )
            )

    if not references:
        return source, 1.0

    # Раскладываем образцы вертикальными колонками.
    columns: list[list[Image.Image]] = []

    current_column: list[Image.Image] = []
    current_height = 0

    for reference in references:
        if (
            current_column
            and current_height + reference.height > source_height
        ):
            columns.append(current_column)
            current_column = []
            current_height = 0

        current_column.append(reference)
        current_height += reference.height

    if current_column:
        columns.append(current_column)

    column_widths = [
        max(image.width for image in column)
        for column in columns
    ]

    total_width = source_width + sum(column_widths)

    combined = Image.new(
        "RGB",
        (total_width, source_height),
        (255, 255, 255),
    )

    combined.paste(source, (0, 0))

    column_x = source_width

    for column, column_width in zip(
        columns,
        column_widths,
    ):
        current_y = 0

        for reference in column:
            combined.paste(
                reference,
                (column_x, current_y),
            )

            current_y += reference.height

        column_x += column_width

    crop_fraction = source_width / total_width

    return combined, crop_fraction


def add_constructor_metadata(
    image_path: Path,
    image: Image.Image,
    constructor_data: dict,
) -> None:
    old_info = image.info or {}

    pnginfo = PngImagePlugin.PngInfo()

    for key, value in old_info.items():
        if (
            isinstance(value, str)
            and key not in {
                "qwen_edit_meta",
                "qwen_constructor",
            }
        ):
            pnginfo.add_text(key, value)

    try:
        edit_meta = json.loads(
            old_info.get("qwen_edit_meta", "{}")
        )
    except Exception:
        edit_meta = {}

    if not isinstance(edit_meta, dict):
        edit_meta = {}

    edit_meta["constructor"] = constructor_data

    pnginfo.add_text(
        "qwen_edit_meta",
        json.dumps(
            edit_meta,
            ensure_ascii=False,
        ),
    )

    pnginfo.add_text(
        "qwen_constructor",
        json.dumps(
            constructor_data,
            ensure_ascii=False,
        ),
    )

    fd, tmp_name = tempfile.mkstemp(
        prefix="qwen_constructor_meta_",
        suffix=".png",
        dir=str(TMP_DIR),
    )

    os.close(fd)

    tmp_path = Path(tmp_name)

    try:
        image.save(
            tmp_path,
            format="PNG",
            pnginfo=pnginfo,
            optimize=False,
        )

        tmp_path.replace(image_path)

    finally:
        tmp_path.unlink(missing_ok=True)
