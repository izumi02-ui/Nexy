"""
Project Nexus

Rolling Memory Summary

The recency window (24 turns in the prompt) is great for "what were we just
talking about" and useless for "that thing I told you last week". This module
bridges the gap: every few turns the older conversation is compressed into a
small long-term summary that always rides along in the prompt.

Design rules, matching the rest of the memory stack:

  * cheap - one small provider call every MEMORY_SUMMARY_INTERVAL turns,
    never per message, and a failure never touches the reply in flight;
  * honest - the summary is labelled as compressed memory, not verified
    facts, and the summarizer is instructed to keep exact names, dates and
    numbers and to drop anything it cannot support from the transcript;
  * bounded - the stored summary is capped (MEMORY_SUMMARY_MAX_CHARS) so
    growing memory cannot eat the prompt budget;
  * optional - MEMORY_SUMMARIZATION=false turns the whole thing off.
"""

import asyncio

from database.memory import get_summary, pending_turns, save_summary

from utils.logger import logger
from utils.settings import settings

#: Transcript chars sent to the summarizer. The newest turns matter most.
TRANSCRIPT_CHAR_BUDGET = 12_000

SYSTEM_PROMPT = """You maintain the long-term memory of Project Nexus.

You receive an existing memory summary (possibly empty) and a newer slice of
conversation between the USER and Nexus. Merge them into one updated summary.

Rules:
- Keep exact names, dates, numbers, places, preferences, promises, ongoing
  projects and anything the user asked to be remembered. Never round or
  "correct" them.
- Keep corrections: if the user replaced an old fact, remember the new one
  and drop the old one.
- Drop small talk, one-off questions, and anything you cannot support from
  the text in front of you. Never invent or speculate.
- Write dense plain prose or short lines - no headings, no preamble, no
  closing remarks. Just the memory.
"""


def _transcript_text(rows: list[dict]) -> str:
    lines = [
        f"{row['role'].upper()}: {row['content']}"
        for row in rows
    ]

    text = "\n".join(lines)

    return text[-TRANSCRIPT_CHAR_BUDGET:]


def build_conversation(
    existing_summary: str,
    rows: list[dict],
) -> list[dict]:
    """The summarizer request: prior summary plus the new turns."""

    from ai.message import system, user

    parts = []

    if existing_summary:
        parts.append(
            "EXISTING MEMORY SUMMARY (merge and update this):\n"
            + existing_summary
        )

    parts.append("NEWER CONVERSATION TO COMPRESS:\n" + _transcript_text(rows))

    return [
        system(SYSTEM_PROMPT),
        user("\n\n".join(parts)),
    ]


async def summarize_now(user_id: int) -> str | None:
    """Compress pending turns into the long-term summary. None = nothing to do."""
    if not getattr(settings, "memory_summarization", True):
        return None

    interval = max(1, int(getattr(settings, "memory_summary_interval", 10)))

    rows, max_id = pending_turns(user_id)

    existing = get_summary(user_id)
    watermark = (existing or {}).get("last_id", 0)

    # Not enough new material yet. The first summary also waits for a full
    # interval so one stray message never triggers a provider call.
    if len(rows) < interval:
        return None

    if max_id <= watermark:
        return None

    try:
        from ai.provider_manager import provider_manager

        conversation = build_conversation(
            (existing or {}).get("summary", ""),
            rows,
        )

        raw = await provider_manager.ask(
            user_id=user_id,
            conversation=conversation,
        )

    except Exception as error:  # noqa: BLE001 - memory never breaks a reply
        logger.warning("Memory summarization failed for %s: %s", user_id, error)

        return None

    if not raw or not raw.strip():
        return None

    cap = int(getattr(settings, "memory_summary_max_chars", 2400))
    summary = raw.strip()[:cap]

    turns = (existing or {}).get("turns", 0) + len(rows)

    try:
        save_summary(
            user_id,
            summary,
            last_id=max_id,
            turns=turns,
        )

    except Exception as error:  # noqa: BLE001
        logger.warning("Memory summary save failed for %s: %s", user_id, error)

        return None

    logger.info(
        "Memory summary updated for %s (%d turns, %d chars).",
        user_id,
        turns,
        len(summary),
    )

    return summary


def schedule(user_id: int) -> None:
    """Fire-and-forget summarization, in the style of the memory extractor."""
    try:
        loop = asyncio.get_running_loop()

    except RuntimeError:
        return

    loop.create_task(summarize_now(user_id))
