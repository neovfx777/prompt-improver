"""
Prompt Optimizer Telegram Bot
Entry point — starts the bot with polling.

Usage:
    python main.py

Requirements:
    1. Fill in BOT_TOKEN in .env (get from @BotFather on Telegram)
    2. Ensure Ollama is running: ollama serve
    3. pip install -r requirements.txt
"""

import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

# Force UTF-8 output on Windows (needed for box-drawing characters in logs)
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

from utils.logger import setup_logging
from config import settings
from llm.client import build_llm_client
from telegram.bot import build_app


def main():
    log = setup_logging(settings.LOG_LEVEL)
    log.info("=" * 60)
    log.info("  Prompt Optimizer Bot  —  starting up")
    log.info("=" * 60)

    # ── Verify config ─────────────────────────────────────────────
    if not settings.BOT_TOKEN or settings.BOT_TOKEN == "YOUR_BOT_TOKEN_HERE":
        log.error(
            "\n\n"
            "  BOT_TOKEN is not set!\n\n"
            "  Steps to get your token:\n"
            "  1. Open Telegram and search for @BotFather\n"
            "  2. Send /newbot\n"
            "  3. Choose a name and username for your bot\n"
            "  4. Copy the token BotFather gives you\n"
            "  5. Open D:\\prompt_improver\\.env\n"
            "  6. Replace YOUR_BOT_TOKEN_HERE with your token\n"
            "  7. Run  python main.py  again\n"
        )
        sys.exit(1)

    # ── Connect to LLM ────────────────────────────────────────────
    try:
        llm_client = build_llm_client()
        log.info(f"LLM ready: {type(llm_client).__name__} / {llm_client.model}")
    except RuntimeError as e:
        log.error(f"LLM setup failed:\n{e}")
        sys.exit(1)

    # ── Build and run Telegram bot ────────────────────────────────
    try:
        app = build_app(llm_client)
        log.info("Bot is running. Press Ctrl+C to stop.")
        log.info(f"Whisper model: {settings.WHISPER_MODEL} (loads on first voice message)")
        app.run_polling(drop_pending_updates=True)
    except RuntimeError as e:
        log.error(str(e))
        sys.exit(1)
    except KeyboardInterrupt:
        log.info("Shutting down.")


if __name__ == "__main__":
    main()
