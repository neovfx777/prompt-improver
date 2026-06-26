"""
Speech-to-text using faster-whisper.
The model is loaded once and cached for the process lifetime.
"""

import asyncio
import logging
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

from config import settings

log = logging.getLogger(__name__)

_model = None  # lazy singleton


def _load_model():
    global _model
    if _model is not None:
        return _model
    from faster_whisper import WhisperModel
    log.info(
        f"Loading Whisper model '{settings.WHISPER_MODEL}' "
        f"[device={settings.WHISPER_DEVICE}, compute={settings.WHISPER_COMPUTE}] — "
        f"first load may take a moment..."
    )
    _model = WhisperModel(
        settings.WHISPER_MODEL,
        device=settings.WHISPER_DEVICE,
        compute_type=settings.WHISPER_COMPUTE,
    )
    log.info("Whisper model loaded.")
    return _model


def _convert_to_wav(input_path: str) -> str:
    """Convert any audio file to 16kHz mono WAV using ffmpeg."""
    out = input_path + "_converted.wav"
    cmd = [
        "ffmpeg", "-y", "-i", input_path,
        "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", out,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg conversion failed: {result.stderr}")
    return out


def _transcribe_sync(audio_path: str) -> str:
    """Synchronous transcription — runs in a thread pool."""
    model = _load_model()

    wav_path = None
    try:
        # Convert to WAV for maximum compatibility
        wav_path = _convert_to_wav(audio_path)
        segments, info = model.transcribe(
            wav_path,
            language="en",
            beam_size=5,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500},
        )
        text = " ".join(seg.text.strip() for seg in segments).strip()
        log.info(f"Transcribed {info.duration:.1f}s of audio → {len(text)} chars")
        return text
    finally:
        if wav_path and os.path.exists(wav_path):
            os.remove(wav_path)


async def transcribe(audio_path: str) -> str:
    """Async wrapper — offloads blocking Whisper call to thread pool."""
    loop = asyncio.get_event_loop()
    text = await loop.run_in_executor(None, _transcribe_sync, audio_path)
    if not text:
        raise ValueError("Transcription produced no text. Audio may be silent or unclear.")
    return text
