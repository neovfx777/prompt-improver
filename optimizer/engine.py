"""
Prompt optimization engine.
Calls the LLM with mode-specific system prompts and parses the response.
"""

import logging
import re
from dataclasses import dataclass
from typing import Optional

from prompts.modes import get_system_prompt, infer_mode, AVAILABLE_MODES

log = logging.getLogger(__name__)


@dataclass
class OptimizationResult:
    original: str
    mode: str
    optimized: str
    suggestions: list[str]


def _parse_response(raw: str) -> tuple[str, list[str]]:
    """
    Parse LLM response for OPTIMIZED: and SUGGESTIONS: sections.
    Falls back gracefully if the model doesn't follow format exactly.
    """
    raw = raw.strip()

    # Extract OPTIMIZED section
    opt_match = re.search(
        r'OPTIMIZED:\s*\n(.*?)(?=\nSUGGESTIONS:|$)',
        raw, re.DOTALL | re.IGNORECASE
    )
    if opt_match:
        optimized = opt_match.group(1).strip()
    else:
        # Fallback: use everything before SUGGESTIONS or the whole response
        parts = re.split(r'\nSUGGESTIONS:', raw, flags=re.IGNORECASE)
        optimized = parts[0].strip()
        # Remove any leading "OPTIMIZED:" label if present
        optimized = re.sub(r'^OPTIMIZED:\s*', '', optimized, flags=re.IGNORECASE).strip()

    # Extract SUGGESTIONS section
    sug_match = re.search(
        r'SUGGESTIONS:\s*\n(.*?)$',
        raw, re.DOTALL | re.IGNORECASE
    )
    suggestions: list[str] = []
    if sug_match:
        lines = sug_match.group(1).strip().splitlines()
        for line in lines:
            line = line.strip()
            if line.startswith('-'):
                line = line[1:].strip()
            if line:
                suggestions.append(line)

    return optimized, suggestions[:4]  # cap at 4 suggestions


async def optimize(
    raw_text: str,
    llm_client,
    explicit_mode: Optional[str] = None,
) -> OptimizationResult:
    """
    Optimize raw_text using the appropriate mode.
    llm_client must have an async generate(system, user) method.
    """
    mode = infer_mode(raw_text, explicit_mode)
    system_prompt = get_system_prompt(mode)

    user_message = (
        f"Here is the raw prompt to optimize:\n\n"
        f"---\n{raw_text.strip()}\n---\n\n"
        f"Apply the optimization rules and return the result in the specified format."
    )

    log.info(f"Optimizing prompt [{mode} mode] — {len(raw_text)} chars input")

    try:
        raw_response = await llm_client.generate(system_prompt, user_message)
    except Exception as e:
        log.error(f"LLM generation failed: {e}")
        raise RuntimeError(f"LLM error: {e}") from e

    optimized, suggestions = _parse_response(raw_response)

    if not optimized:
        log.warning("Parser found no OPTIMIZED section — using raw response")
        optimized = raw_response

    log.info(f"Optimization done — {len(optimized)} chars output, {len(suggestions)} suggestions")

    return OptimizationResult(
        original=raw_text.strip(),
        mode=mode,
        optimized=optimized,
        suggestions=suggestions,
    )


def format_output(result: OptimizationResult) -> str:
    """Format the result for Telegram display (markdown-safe)."""
    sep = "━" * 25

    lines = [
        sep,
        f"*Original Prompt* [{result.mode.upper()} mode]",
        sep,
        result.original,
        "",
        sep,
        "*Optimized Prompt*",
        sep,
        result.optimized,
    ]

    if result.suggestions:
        lines += [
            "",
            sep,
            "*Suggestions*",
            sep,
        ]
        for s in result.suggestions:
            lines.append(f"• {s}")

    return "\n".join(lines)
