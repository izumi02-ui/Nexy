"""
Project Nexus

Memory Manager

Stores recent conversations for each user.
"""

from database.database import database
from utils.settings import settings
from utils.logger import logger


def add_message(
    user_id: int,
    role: str,
    content: str
):
    """
    Save a conversation message.
    """

    database.execute(
        """
        INSERT INTO memories(
            user_id,
            role,
            content
        )
        VALUES (?, ?, ?)
        """,
        (
            user_id,
            role,
            content
        )
    )


def get_memory(user_id: int):

    rows = database.fetchall(
        """
        SELECT role, content
        FROM memories
        WHERE user_id = ?
        ORDER BY id DESC
        LIMIT ?
        """,
        (
            user_id,
            settings.memory_limit
        )
    )

    rows.reverse()

    return [
        {
            "role": row["role"],
            "content": row["content"]
        }
        for row in rows
    ]


def clear_memory(user_id: int):

    database.execute(
        """
        DELETE FROM memories
        WHERE user_id = ?
        """,
        (user_id,)
    )

    database.execute(
        """
        DELETE FROM memory_summaries
        WHERE user_id = ?
        """,
        (user_id,)
    )

    logger.info(
        f"Cleared memory for {user_id}"
    )


# ==========================================
# Rolling long-term summary
# ==========================================


def get_summary(user_id: int) -> dict | None:
    """The stored long-term summary, or None when there is none yet."""

    row = database.fetchone(
        """
        SELECT summary, last_id, turns, updated_at
        FROM memory_summaries
        WHERE user_id = ?
        """,
        (user_id,)
    )

    if not row:
        return None

    return {
        "summary": row["summary"] or "",
        "last_id": int(row["last_id"] or 0),
        "turns": int(row["turns"] or 0),
        "updated_at": row["updated_at"],
    }


def save_summary(
    user_id: int,
    summary: str,
    *,
    last_id: int,
    turns: int,
):
    """Persist (or replace) the long-term summary for a user."""

    database.execute(
        """
        INSERT INTO memory_summaries(user_id, summary, last_id, turns, updated_at)
        VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
        ON CONFLICT(user_id) DO UPDATE SET
            summary = excluded.summary,
            last_id = excluded.last_id,
            turns = excluded.turns,
            updated_at = CURRENT_TIMESTAMP
        """,
        (
            user_id,
            summary,
            int(last_id),
            int(turns),
        )
    )


def pending_turns(user_id: int, *, limit: int = 60) -> tuple[list[dict], int]:
    """
    Rows newer than the summarized watermark, plus the highest row id.

    This is the raw material for the rolling summary: anything the summary
    has not covered yet.
    """

    watermark = (get_summary(user_id) or {}).get("last_id", 0)

    rows = database.fetchall(
        """
        SELECT id, role, content
        FROM memories
        WHERE user_id = ? AND id > ?
        ORDER BY id DESC
        LIMIT ?
        """,
        (
            user_id,
            int(watermark),
            int(limit),
        )
    )

    rows.reverse()

    max_id = watermark

    for row in rows:
        max_id = max(max_id, int(row["id"]))

    return [
        {
            "id": int(row["id"]),
            "role": row["role"],
            "content": row["content"],
        }
        for row in rows
    ], max_id


def memory_stats(user_id: int) -> dict:
    """Counts behind /memory: stored turns and summary coverage."""

    row = database.fetchone(
        """
        SELECT COUNT(*) AS total, COALESCE(MAX(id), 0) AS last_id
        FROM memories
        WHERE user_id = ?
        """,
        (user_id,)
    )

    summary = get_summary(user_id)

    return {
        "turns": int(row["total"] or 0) if row else 0,
        "last_id": int(row["last_id"] or 0) if row else 0,
        "summarized_turns": (summary or {}).get("turns", 0),
        "summary": (summary or {}).get("summary") or "",
        "summary_updated_at": (summary or {}).get("updated_at"),
    }
