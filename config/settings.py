"""Central configuration loaded from .env"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent / '.env')

# ── Telegram ──────────────────────────────────────────────────────────────────
BOT_TOKEN: str = os.getenv('BOT_TOKEN', '')

# ── LLM ───────────────────────────────────────────────────────────────────────
OLLAMA_URL: str   = os.getenv('OLLAMA_URL', 'http://localhost:11434')
OLLAMA_MODEL: str = os.getenv('OLLAMA_MODEL', '')        # blank = auto-detect
LMSTUDIO_URL: str = os.getenv('LMSTUDIO_URL', '')

# ── Speech ────────────────────────────────────────────────────────────────────
WHISPER_MODEL: str   = os.getenv('WHISPER_MODEL',   'large-v3')
WHISPER_DEVICE: str  = os.getenv('WHISPER_DEVICE',  'cpu')
WHISPER_COMPUTE: str = os.getenv('WHISPER_COMPUTE', 'int8')

# ── Bot ───────────────────────────────────────────────────────────────────────
DEFAULT_MODE: str      = os.getenv('DEFAULT_MODE', 'general')
MAX_PROMPT_LENGTH: int = int(os.getenv('MAX_PROMPT_LENGTH', '8000'))
LOG_LEVEL: str         = os.getenv('LOG_LEVEL', 'INFO')

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT_DIR  = Path(__file__).parent.parent
LOGS_DIR  = ROOT_DIR / 'logs'
AUDIO_TMP = ROOT_DIR / 'logs' / 'audio_tmp'
LOGS_DIR.mkdir(exist_ok=True)
AUDIO_TMP.mkdir(exist_ok=True)
