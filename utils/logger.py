"""Logging setup — call setup_logging() once at startup."""

import logging
import sys
from pathlib import Path
from logging.handlers import RotatingFileHandler


def setup_logging(level: str = 'INFO') -> logging.Logger:
    log_level = getattr(logging, level.upper(), logging.INFO)
    fmt = '%(asctime)s [%(levelname)s] %(name)s: %(message)s'
    datefmt = '%Y-%m-%d %H:%M:%S'
    formatter = logging.Formatter(fmt, datefmt)

    root = logging.getLogger()
    root.setLevel(log_level)
    root.handlers.clear()

    # Console
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(log_level)
    ch.setFormatter(formatter)
    root.addHandler(ch)

    # Rotating file — 5 MB × 3 files
    log_path = Path(__file__).parent.parent / 'logs' / 'bot.log'
    fh = RotatingFileHandler(log_path, maxBytes=5_000_000, backupCount=3,
                             encoding='utf-8')
    fh.setLevel(log_level)
    fh.setFormatter(formatter)
    root.addHandler(fh)

    # Silence noisy libraries
    logging.getLogger('httpx').setLevel(logging.WARNING)
    logging.getLogger('httpcore').setLevel(logging.WARNING)
    logging.getLogger('telegram').setLevel(logging.WARNING)

    return logging.getLogger('promptbot')
