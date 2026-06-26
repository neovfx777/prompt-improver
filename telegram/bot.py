"""
Telegram bot setup and application factory.
"""

import logging
from telegram.ext import (
    Application, CommandHandler, MessageHandler,
    filters,
)

from config import settings
from prompts.modes import AVAILABLE_MODES
from telegram.handlers import (
    cmd_start, cmd_help, cmd_mode, cmd_reset,
    handle_text, handle_voice, handle_error,
    make_mode_handler,
)

log = logging.getLogger(__name__)


def build_app(llm_client) -> Application:
    if not settings.BOT_TOKEN or settings.BOT_TOKEN == "YOUR_BOT_TOKEN_HERE":
        raise RuntimeError(
            "BOT_TOKEN not set.\n"
            "1. Message @BotFather on Telegram\n"
            "2. Send /newbot and follow the steps\n"
            "3. Copy the token into .env  →  BOT_TOKEN=<your_token>"
        )

    app = (
        Application.builder()
        .token(settings.BOT_TOKEN)
        .build()
    )

    # Store LLM client in shared bot data
    app.bot_data["llm_client"] = llm_client

    # ── Static commands ───────────────────────────────────────────────────────
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("help",  cmd_help))
    app.add_handler(CommandHandler("mode",  cmd_mode))
    app.add_handler(CommandHandler("reset", cmd_reset))

    # ── Mode commands (one per mode) ──────────────────────────────────────────
    for mode in AVAILABLE_MODES:
        app.add_handler(CommandHandler(mode, make_mode_handler(mode)))

    # ── Message handlers ──────────────────────────────────────────────────────
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))
    app.add_handler(MessageHandler(filters.VOICE, handle_voice))

    # ── Error handler ─────────────────────────────────────────────────────────
    app.add_error_handler(handle_error)

    log.info("Telegram bot application built successfully.")
    return app
