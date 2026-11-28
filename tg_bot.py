
from __future__ import annotations

import asyncio
import base64
import logging
import os
import random
import re
import tempfile
import threading
from pathlib import Path
from typing import Callable

from PIL import Image, ImageOps

logger = logging.getLogger(__name__)

try:
    from telegram import Update
    from telegram.ext import (
        Application,
        CommandHandler,
        ContextTypes,
        MessageHandler,
        filters,
    )
except ImportError:  # pragma: no cover
    Update = object  # type: ignore
    Application = None  # type: ignore
    CommandHandler = None  # type: ignore
    ContextTypes = object  # type: ignore
    MessageHandler = None  # type: ignore
    filters = None  # type: ignore


GenerateSyncFn = Callable[
    [Image.Image, Path | None, str, str], tuple[Image.Image, Path]
]
DescribeSyncFn = Callable[[Image.Image, str], str]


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


def _contains_secret_word(text: str, secret_word: str) -> bool:
    if not secret_word:
        return True

    cleaned = text.strip()

    if not cleaned:
        return False

    if cleaned == secret_word:
        return True

    pattern = r"(?<!\w)" + re.escape(secret_word) + r"(?!\w)"
    return re.search(pattern, cleaned) is not None


def _strip_secret_word(text: str, secret_word: str) -> str:
    if not secret_word:
        return text.strip()

    cleaned = text.strip()

    if cleaned == secret_word:
        return ""

    pattern = r"(?<!\w)" + re.escape(secret_word) + r"(?!\w)"
    return re.sub(pattern, " ", cleaned).strip()


def parse_prompt_and_negative(text: str) -> tuple[str, str]:
    """Split a Telegram message at a standalone '-n' line.

    Everything before the marker is the positive prompt; everything after it
    is the negative prompt. Also accepts '-n negative text' on one line.
    """
    lines = (text or "").strip().splitlines()

    marker_index: int | None = None
    inline_negative = ""

    for i, line in enumerate(lines):
        match = re.match(r"^\s*-n(?:\s+(.*))?$", line)

        if match:
            marker_index = i
            inline_negative = (match.group(1) or "").strip()
            break

    if marker_index is None:
        return "\n".join(lines).strip(), ""

    positive = "\n".join(lines[:marker_index]).strip()

    negative_parts = [inline_negative] if inline_negative else []
    negative_parts.extend(lines[marker_index + 1:])

    negative = "\n".join(negative_parts).strip()

    return positive, negative


def shuffle_prompt_parts(prompt: str) -> str:
    """Randomly shuffle prompt fragments separated by commas or newlines."""

    parts = re.split(r"[,\r\n]+", prompt)

    parts = [
        part.strip()
        for part in parts
        if part.strip()
    ]

    random.shuffle(parts)

    return ", ".join(parts)


def is_bot_enabled(env_map: dict[str, str] | None = None) -> bool:
    src = env_map if env_map is not None else {}

    raw_switch = (
        src.get("ENABLE_TG_BOT")
        or src.get("TG_BOT_ENABLED")
        or src.get("BOT_ENABLED")
    )

    enabled = _parse_bool(raw_switch, default=True)
    token = (src.get("BOT_TOKEN") or "").strip()

    if enabled and not token:
        print("[tg_bot] ENABLE_TG_BOT включён, но BOT_TOKEN пустой.")

    if enabled and Application is None:
        print("[tg_bot] Не установлен python-telegram-bot.")

    return bool(enabled and token and Application is not None)


class TelegramEditBotRunner:
    """Telegram-бот для редактирования изображений через Qwen-Image-Edit.

    Фото без caption сохраняется как текущий исходник.
    Текст или caption запускает генерацию.

    Строка '-n' отделяет негативный промпт.

    /describe отправляет последнее изображение в vision API.

    /random перемешивает части положительного промпта,
    разделённые запятыми или переносами строк.
    """

    def __init__(
        self,
        token: str,
        tmp_dir: Path,
        generate_fn: GenerateSyncFn,
        describe_fn: DescribeSyncFn | None = None,
        secret_word: str = "",
    ) -> None:
        self.token = token.strip()

        self.tmp_dir = tmp_dir
        self.tmp_dir.mkdir(parents=True, exist_ok=True)

        self.generate_fn = generate_fn
        self.describe_fn = describe_fn
        self.secret_word = secret_word.strip()

        self._unlocked_chats: set[int] = set()

        self._last_image: Image.Image | None = None
        self._last_image_path: Path | None = None

        self._busy = False

        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._app: Application | None = None

        self._stop_event = threading.Event()

    def _is_chat_authorized(
        self,
        chat_id: int | None,
        text_content: str,
    ) -> bool:
        if not self.secret_word:
            return True

        if chat_id is not None and chat_id in self._unlocked_chats:
            return True

        if _contains_secret_word(text_content, self.secret_word):
            if chat_id is not None:
                self._unlocked_chats.add(chat_id)

                print(
                    f"[tg_bot] Чат {chat_id} разблокирован по SECRET_WORD."
                )

            return True

        return False

    def _save_temp_image(
        self,
        pil_img: Image.Image,
    ) -> tuple[Image.Image, Path]:

        normalized = ImageOps.exif_transpose(pil_img).convert("RGB")

        fd, name = tempfile.mkstemp(
            prefix="tg_src_",
            suffix=".png",
            dir=str(self.tmp_dir),
        )

        os.close(fd)

        path = Path(name)

        normalized.save(
            path,
            format="PNG",
            optimize=False,
        )

        return normalized.copy(), path

    async def _download_photo(
        self,
        update: Update,
        context: ContextTypes.DEFAULT_TYPE,
    ) -> tuple[Image.Image, Path] | None:

        if not update.message or not update.message.photo:
            return None

        best = update.message.photo[-1]

        tg_file = await context.bot.get_file(best.file_id)

        fd, raw_name = tempfile.mkstemp(
            prefix="tg_dl_",
            suffix=".jpg",
            dir=str(self.tmp_dir),
        )

        os.close(fd)

        dl_path = Path(raw_name)

        try:
            await tg_file.download_to_drive(
                custom_path=str(dl_path)
            )

            with Image.open(dl_path) as im:
                return self._save_temp_image(im)

        finally:
            try:
                dl_path.unlink(missing_ok=True)
            except OSError:
                pass

    async def _run_generation_and_reply(
        self,
        update: Update,
        img: Image.Image,
        src_path: Path | None,
        prompt: str,
        negative_prompt: str = "",
    ) -> None:

        if not update.message:
            return

        loop = asyncio.get_running_loop()

        print(
            "[tg_bot] Запуск генерации sd-cli: "
            f"prompt={prompt!r}, "
            f"negative_prompt={negative_prompt!r}"
        )

        out_img, out_path = await loop.run_in_executor(
            None,
            lambda: self.generate_fn(
                img.copy(),
                src_path,
                prompt,
                negative_prompt,
            ),
        )

        send_path = out_path
        temp_send: Path | None = None

        if not send_path or not send_path.exists():

            fd, sname = tempfile.mkstemp(
                prefix="tg_out_",
                suffix=".png",
                dir=str(self.tmp_dir),
            )

            os.close(fd)

            temp_send = Path(sname)

            out_img.save(
                temp_send,
                format="PNG",
                optimize=False,
            )

            send_path = temp_send

        try:
            with send_path.open("rb") as fh:
                await update.message.reply_photo(photo=fh)

            print(f"[tg_bot] Результат отправлен: {send_path}")

        finally:
            if temp_send:
                try:
                    temp_send.unlink(missing_ok=True)
                except OSError:
                    pass

    async def _on_photo(
        self,
        update: Update,
        context: ContextTypes.DEFAULT_TYPE,
    ) -> None:

        if not update.message or not update.message.photo or self._busy:
            return

        chat_id = (
            update.message.chat_id
            if update.message.chat
            else None
        )

        raw_caption = (update.message.caption or "").strip()

        if not self._is_chat_authorized(chat_id, raw_caption):
            return

        caption = (
            _strip_secret_word(raw_caption, self.secret_word)
            if self.secret_word
            else raw_caption
        )

        if caption.startswith("/"):
            return

        try:
            downloaded = await self._download_photo(update, context)

            if downloaded is None:
                return

            self._last_image, self._last_image_path = downloaded

            print(
                f"[tg_bot] Получено и сохранено фото: "
                f"{self._last_image_path}"
            )

            if caption:
                prompt, negative_prompt = parse_prompt_and_negative(caption)

                if not prompt:
                    await update.message.reply_text(
                        "Не найден основной промпт перед строкой -n."
                    )
                    return

                self._busy = True

                try:
                    await self._run_generation_and_reply(
                        update,
                        self._last_image,
                        self._last_image_path,
                        prompt,
                        negative_prompt,
                    )
                finally:
                    self._busy = False

        except Exception as exc:
            self._busy = False

            logger.exception(
                "[tg_bot] Ошибка при обработке фото: %s",
                exc,
            )

            print(f"[tg_bot] Ошибка при обработке фото: {exc}")

    async def _on_text(
        self,
        update: Update,
        context: ContextTypes.DEFAULT_TYPE,
    ) -> None:

        if not update.message or not update.message.text or self._busy:
            return

        chat_id = (
            update.message.chat_id
            if update.message.chat
            else None
        )

        raw_text = update.message.text.strip()

        if not raw_text:
            return

        was_authorized = (
            chat_id is not None
            and chat_id in self._unlocked_chats
        )

        if not self._is_chat_authorized(chat_id, raw_text):
            return

        if (
            self.secret_word
            and not was_authorized
            and raw_text == self.secret_word
        ):
            return

        cleaned = (
            _strip_secret_word(raw_text, self.secret_word)
            if self.secret_word
            else raw_text
        )

        if not cleaned or cleaned.startswith("/"):
            return

        if self._last_image is None:
            print(
                "[tg_bot] Получен текст, "
                "но сохранённого изображения ещё нет."
            )
            return

        prompt, negative_prompt = parse_prompt_and_negative(cleaned)

        if not prompt:
            await update.message.reply_text(
                "Не найден основной промпт перед строкой -n."
            )
            return

        self._busy = True

        try:
            await self._run_generation_and_reply(
                update,
                self._last_image,
                self._last_image_path,
                prompt,
                negative_prompt,
            )

        except Exception as exc:
            logger.exception(
                "[tg_bot] Ошибка при генерации по тексту: %s",
                exc,
            )

            print(f"[tg_bot] Ошибка при генерации по тексту: {exc}")

            await update.message.reply_text(
                f"Ошибка генерации: {exc}"
            )

        finally:
            self._busy = False

    async def _on_random(
        self,
        update: Update,
        context: ContextTypes.DEFAULT_TYPE,
    ) -> None:
        """Generate an image using a randomly shuffled positive prompt."""

        if not update.message:
            return

        chat_id = (
            update.message.chat_id
            if update.message.chat
            else None
        )

        raw_command = update.message.text or "/random"

        # Получаем весь текст после команды, сохраняя переносы строк.
        command_match = re.match(
            r"^/random(?:@\w+)?(?:\s+|$)",
            raw_command,
            flags=re.IGNORECASE,
        )

        if command_match:
            raw_prompt = raw_command[command_match.end():].strip()
        else:
            raw_prompt = ""

        if not self._is_chat_authorized(chat_id, raw_prompt):
            return

        if self._busy:
            return

        if self._last_image is None:
            await update.message.reply_text(
                "Сначала отправь изображение, которое нужно изменить."
            )
            return

        # Убираем секретное слово, если оно использовалось
        # для первичной авторизации чата.
        cleaned = (
            _strip_secret_word(raw_prompt, self.secret_word)
            if self.secret_word
            else raw_prompt
        )

        if not cleaned:
            await update.message.reply_text(
                "Укажи промпт после команды /random."
            )
            return

        # Сначала отделяем негативный промпт.
        prompt, negative_prompt = parse_prompt_and_negative(cleaned)

        if not prompt:
            await update.message.reply_text(
                "Не найден основной промпт перед строкой -n."
            )
            return

        # Перемешиваем только положительный промпт.
        shuffled_prompt = shuffle_prompt_parts(prompt)

        print(
            "[tg_bot] Команда /random: "
            f"original={prompt!r}, "
            f"shuffled={shuffled_prompt!r}, "
            f"negative={negative_prompt!r}"
        )

        self._busy = True

        try:
            await self._run_generation_and_reply(
                update,
                self._last_image,
                self._last_image_path,
                shuffled_prompt,
                negative_prompt,
            )

        except Exception as exc:
            logger.exception(
                "[tg_bot] Ошибка при случайной генерации: %s",
                exc,
            )

            print(
                f"[tg_bot] Ошибка при случайной генерации: {exc}"
            )

            await update.message.reply_text(
                f"Ошибка генерации: {exc}"
            )

        finally:
            self._busy = False

    async def _on_describe(
        self,
        update: Update,
        context: ContextTypes.DEFAULT_TYPE,
    ) -> None:

        if not update.message:
            return

        chat_id = (
            update.message.chat_id
            if update.message.chat
            else None
        )

        # Берём аргумент из исходного текста команды,
        # а не context.args, чтобы сохранить переносы строк.
        raw_command = update.message.text or "/describe"

        command_match = re.match(
            r"^/describe(?:@\w+)?(?:\s+|$)",
            raw_command,
            flags=re.IGNORECASE,
        )

        auth_text = (
            raw_command[command_match.end():]
            if command_match
            else ""
        )

        if not self._is_chat_authorized(chat_id, auth_text):
            return

        if self._busy:
            return

        if self._last_image is None:
            await update.message.reply_text(
                "Сначала отправь изображение, которое нужно описать."
            )
            return

        if self.describe_fn is None:
            await update.message.reply_text(
                "Описание не настроено. "
                "Проверь VISION_API_URL и VISION_API_MODEL в .env."
            )
            return

        self._busy = True

        try:
            loop = asyncio.get_running_loop()

            user_instruction = _strip_secret_word(
                auth_text,
                self.secret_word,
            )

            description_prompt = await loop.run_in_executor(
                None,
                lambda: self.describe_fn(
                    self._last_image.copy(),
                    user_instruction,
                ),
            )

            description_prompt = (
                description_prompt or ""
            ).strip()

            if not description_prompt:
                raise RuntimeError(
                    "Vision-модель вернула пустой ответ."
                )

            # Telegram ограничивает длину одного текстового сообщения
            # 4096 символами.
            for start in range(0, len(description_prompt), 4000):
                await update.message.reply_text(
                    description_prompt[start:start + 4000]
                )

        except Exception as exc:
            logger.exception(
                "[tg_bot] Ошибка описания изображения: %s",
                exc,
            )

            await update.message.reply_text(
                f"Не удалось описать изображение: {exc}"
            )

        finally:
            self._busy = False

    async def _on_error(
        self,
        update: object,
        context: ContextTypes.DEFAULT_TYPE,
    ) -> None:

        logger.error(
            "[tg_bot] Ошибка апдейта: %s",
            context.error,
        )

        print(f"[tg_bot] Ошибка апдейта: {context.error}")

    def _thread_main(self) -> None:

        loop = asyncio.new_event_loop()

        self._loop = loop

        asyncio.set_event_loop(loop)

        app = (
            Application.builder()
            .token(self.token)
            .connect_timeout(30.0)
            .read_timeout(30.0)
            .write_timeout(60.0)
            .build()
        )

        self._app = app

        # Регистрируем команды.
        app.add_handler(
            CommandHandler("describe", self._on_describe)
        )

        app.add_handler(
            CommandHandler("random", self._on_random)
        )

        # Обработка фотографий и обычного текста.
        app.add_handler(
            MessageHandler(filters.PHOTO, self._on_photo)
        )

        app.add_handler(
            MessageHandler(
                filters.TEXT & (~filters.COMMAND),
                self._on_text,
            )
        )

        app.add_error_handler(self._on_error)

        async def _runner() -> None:

            await app.initialize()
            await app.start()

            assert app.updater is not None

            await app.updater.start_polling(
                drop_pending_updates=False
            )

            print(
                "[tg_bot] Telegram-бот запущен. "
                "Команды: /describe, /random"
            )

            while not self._stop_event.is_set():
                await asyncio.sleep(0.25)

            await app.updater.stop()
            await app.stop()
            await app.shutdown()

        try:
            loop.run_until_complete(_runner())

        except Exception as exc:
            logger.exception(
                "Ошибка работы Telegram-бота: %s",
                exc,
            )

            print(
                f"[tg_bot] Критическая ошибка polling: {exc}"
            )

        finally:
            try:
                loop.run_until_complete(
                    loop.shutdown_asyncgens()
                )
            except Exception:
                pass

            loop.close()

            self._loop = None
            self._app = None

    def start(self) -> None:

        if self._thread and self._thread.is_alive():
            return

        self._stop_event.clear()

        self._thread = threading.Thread(
            target=self._thread_main,
            name="tg-edit-bot",
            daemon=True,
        )

        self._thread.start()

    def stop(self) -> None:

        self._stop_event.set()

        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5.0)

        print("[tg_bot] Telegram-бот остановлен.")


def start_telegram_bot(
    env_map: dict[str, str],
    tmp_dir: Path,
    generate_fn: GenerateSyncFn,
    describe_fn: DescribeSyncFn | None = None,
) -> TelegramEditBotRunner | None:

    if not is_bot_enabled(env_map):
        print(
            "[tg_bot] Telegram-бот отключён настройкой "
            "или не задан BOT_TOKEN."
        )
        return None

    runner = TelegramEditBotRunner(
        token=env_map["BOT_TOKEN"].strip(),
        tmp_dir=tmp_dir,
        generate_fn=generate_fn,
        describe_fn=describe_fn,
        secret_word=(
            env_map.get("SECRET_WORD") or ""
        ).strip(),
    )

    runner.start()

    return runner
