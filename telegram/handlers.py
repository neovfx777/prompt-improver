"""
Telegram message handlers.
All handlers receive the shared llm_client via application.bot_data.
"""

import logging
import os
import tempfile
from pathlib import Path

from telegram import Update
from telegram.ext import ContextTypes
from telegram.constants import ParseMode, ChatAction

from config import settings
from optimizer.engine import optimize, format_output
from prompts.modes import AVAILABLE_MODES, infer_mode
from speech import transcriber

log = logging.getLogger(__name__)

_SEP = "━" * 25

# ── Helpers ───────────────────────────────────────────────────────────────────

def _llm(context: ContextTypes.DEFAULT_TYPE):
    return context.application.bot_data["llm_client"]


def _get_user_mode(context: ContextTypes.DEFAULT_TYPE) -> str | None:
    return context.user_data.get("mode")


def _set_user_mode(context: ContextTypes.DEFAULT_TYPE, mode: str):
    context.user_data["mode"] = mode


async def _send_long(update: Update, text: str):
    """Send text, splitting at 4096-char Telegram limit if needed."""
    MAX = 4096
    for i in range(0, len(text), MAX):
        await update.message.reply_text(
            text[i:i + MAX],
            parse_mode=ParseMode.MARKDOWN,
        )


async def _run_optimization(update: Update, context: ContextTypes.DEFAULT_TYPE,
                            raw_text: str, explicit_mode: str | None = None):
    if len(raw_text) > settings.MAX_PROMPT_LENGTH:
        await update.message.reply_text(
            f"⚠️ Prompt too long ({len(raw_text)} chars). Max: {settings.MAX_PROMPT_LENGTH}."
        )
        return

    await context.bot.send_chat_action(
        chat_id=update.effective_chat.id,
        action=ChatAction.TYPING,
    )

    mode = explicit_mode or _get_user_mode(context)
    llm  = _llm(context)

    try:
        result = await optimize(raw_text, llm, explicit_mode=mode)
        output = format_output(result)
        await _send_long(update, output)
    except Exception as e:
        log.error(f"Optimization error: {e}", exc_info=True)
        await update.message.reply_text(
            f"❌ Error during optimization:\n`{e}`",
            parse_mode=ParseMode.MARKDOWN,
        )


# ── Command handlers ──────────────────────────────────────────────────────────

async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    modes = "  ".join(f"`/{m}`" for m in AVAILABLE_MODES)
    text = (
        f"*Prompt Optimizer Bot*\n\n"
        f"Send me any text or voice message and I'll transform it into "
        f"a highly optimized AI prompt.\n\n"
        f"*Available modes:*\n{modes}\n\n"
        f"Set a mode with `/general`, `/code`, etc. — or I'll auto-detect it.\n"
        f"Type `/help` for full guide."
    )
    await update.message.reply_text(text, parse_mode=ParseMode.MARKDOWN)


async def cmd_help(update: Update, context: ContextTypes.DEFAULT_TYPE):
    mode_desc = {
        "general":    "Best practices for any AI model",
        "code":       "Clean, production-ready code prompts",
        "codex":      "GitHub Copilot / code-completion style",
        "claude":     "Anthropic Claude optimized (XML tags, reasoning)",
        "chatgpt":    "OpenAI GPT optimized",
        "gemini":     "Google Gemini optimized",
        "image":      "Midjourney / DALL-E / Stable Diffusion",
        "video":      "Sora / Runway / Kling video generation",
        "business":   "Executive, strategic, professional output",
        "research":   "Academic, analytical, cited output",
        "translate":  "Accurate, context-aware translation",
        "developer":  "System design, architecture, API prompts",
    }
    lines = ["*Prompt Optimizer — Commands*\n"]
    for mode, desc in mode_desc.items():
        lines.append(f"`/{mode}` — {desc}")
    lines += [
        "",
        "`/mode` — Show current mode",
        "`/reset` — Reset to auto-detect",
        "",
        "*Usage:*",
        "1. Set mode: `/code`",
        "2. Send your raw prompt as text or voice",
        "3. Get back a fully optimized version",
        "",
        "Or just send your prompt — I'll detect the mode automatically.",
    ]
    await update.message.reply_text("\n".join(lines), parse_mode=ParseMode.MARKDOWN)


async def cmd_mode(update: Update, context: ContextTypes.DEFAULT_TYPE):
    current = _get_user_mode(context) or "auto-detect"
    await update.message.reply_text(
        f"Current mode: `{current}`\n"
        f"Use `/general`, `/code`, `/image`, etc. to change it.",
        parse_mode=ParseMode.MARKDOWN,
    )


async def cmd_reset(update: Update, context: ContextTypes.DEFAULT_TYPE):
    _set_user_mode(context, None)
    await update.message.reply_text("✅ Mode reset to auto-detect.")


def make_mode_handler(mode: str):
    """Factory: creates a handler that sets user mode and confirms."""
    async def handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
        # If there's text after the command, optimize it immediately
        args = " ".join(context.args) if context.args else ""
        _set_user_mode(context, mode)
        if args.strip():
            await _run_optimization(update, context, args.strip(), explicit_mode=mode)
        else:
            await update.message.reply_text(
                f"✅ Mode set to *{mode}*.\n"
                f"Send your prompt now (text or voice).",
                parse_mode=ParseMode.MARKDOWN,
            )
    return handler


# ── Message handlers ──────────────────────────────────────────────────────────

async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = (update.message.text or "").strip()
    if not text:
        return
    log.info(f"Text from user {update.effective_user.id}: {text[:80]}")
    await _run_optimization(update, context, text)


async def handle_voice(update: Update, context: ContextTypes.DEFAULT_TYPE):
    voice = update.message.voice
    if not voice:
        return

    log.info(f"Voice message from user {update.effective_user.id} — {voice.duration}s")

    await update.message.reply_text("🎙️ Transcribing your voice message...")
    await context.bot.send_chat_action(
        chat_id=update.effective_chat.id,
        action=ChatAction.TYPING,
    )

    # Download OGG from Telegram
    tmp_dir  = settings.AUDIO_TMP
    ogg_path = str(tmp_dir / f"{voice.file_id}.ogg")

    try:
        tg_file = await context.bot.get_file(voice.file_id)
        await tg_file.download_to_drive(ogg_path)

        transcript = await transcriber.transcribe(ogg_path)
        log.info(f"Transcript: {transcript[:100]}")

        await update.message.reply_text(
            f"*Transcription:*\n{transcript}",
            parse_mode=ParseMode.MARKDOWN,
        )
        await _run_optimization(update, context, transcript)

    except Exception as e:
        log.error(f"Voice processing error: {e}", exc_info=True)
        await update.message.reply_text(
            f"❌ Could not process voice message:\n`{e}`",
            parse_mode=ParseMode.MARKDOWN,
        )
    finally:
        if os.path.exists(ogg_path):
            os.remove(ogg_path)


async def handle_error(update: object, context: ContextTypes.DEFAULT_TYPE):
    log.error(f"Telegram error: {context.error}", exc_info=context.error)
