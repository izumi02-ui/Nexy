"""
Extended memory: a bigger recency window (24 turns in every prompt) plus a
rolling long-term summary compressed from older turns - so Nexy remembers
more than the last few exchanges without growing the prompt without bound.
"""

import asyncio


def make_turns(user_id, count):
    from database.memory import add_message

    for i in range(count):
        add_message(user_id, "user", f"message number {i} about my project")
        add_message(user_id, "assistant", f"reply number {i}")


# ==========================================
# The recency window
# ==========================================


def test_get_memory_returns_the_extended_window(monkeypatch):
    from database.memory import get_memory
    from utils.settings import settings

    user = 700_001
    make_turns(user, 20)  # 40 rows

    monkeypatch.setattr(settings, "memory_limit", 40)

    rows = get_memory(user)

    assert len(rows) == 40
    assert rows[0]["content"] == "message number 0 about my project"
    assert rows[-1]["content"] == "reply number 19"

    monkeypatch.setattr(settings, "memory_limit", 6)

    rows = get_memory(user)

    assert len(rows) == 6
    assert rows[-1]["content"] == "reply number 19"


def test_recent_turns_ride_in_the_prompt():
    from ai.conversation_manager import CHAR_BUDGET, MAX_MEMORY_MESSAGES, conversation_manager

    assert MAX_MEMORY_MESSAGES >= 24
    assert CHAR_BUDGET >= 30_000

    user = 700_002
    make_turns(user, 20)  # 40 rows - more than the prompt window

    conversation = asyncio.run(
        conversation_manager.build(user_id=user, message="what was my project again?")
    )

    remembered = [
        m for m in conversation if m["role"] in ("user", "assistant")
    ]

    # The window plus the fresh question - far more than the old 12.
    assert len(remembered) - 1 >= 20

    joined = "\n".join(str(m.get("content")) for m in remembered)

    assert "message number 0" not in joined  # oldest fall out of the window
    assert "reply number 19" in joined


# ==========================================
# The rolling long-term summary
# ==========================================


def test_summary_roundtrip_and_pending_turns():
    from database.memory import get_summary, pending_turns, save_summary

    user = 700_003

    assert get_summary(user) is None

    make_turns(user, 5)  # 10 rows

    rows, max_id = pending_turns(user)

    assert len(rows) == 10
    assert max_id > 0

    save_summary(
        user,
        "They are building a Discord bot called Nexus.",
        last_id=max_id,
        turns=10,
    )

    stored = get_summary(user)

    assert "Discord bot" in stored["summary"]
    assert stored["last_id"] == max_id
    assert stored["turns"] == 10

    rows, after = pending_turns(user)

    assert rows == []
    assert after == max_id


def test_memory_summary_rides_in_the_prompt():
    from ai.conversation_manager import conversation_manager
    from database.memory import save_summary

    user = 700_004

    save_summary(
        user,
        "They prefer dark mode and use Neovim.",
        last_id=0,
        turns=5,
    )

    conversation = asyncio.run(
        conversation_manager.build(user_id=user, message="hey")
    )

    system_text = "\n".join(
        m["content"] for m in conversation if m["role"] == "system"
    )

    assert "Long-term memory of earlier conversations" in system_text
    assert "dark mode" in system_text
    assert "not verified outside facts" in system_text


def test_summarize_now_compresses_and_advances_watermark(monkeypatch):
    from ai import memory_summary
    from ai.provider_manager import provider_manager
    from database.memory import get_summary
    from utils.settings import settings

    user = 700_005

    monkeypatch.setattr(settings, "memory_summarization", True)
    monkeypatch.setattr(settings, "memory_summary_interval", 4)

    calls = []

    async def fake_ask(user_id, conversation, **kwargs):
        calls.append(conversation)

        return "The user is building Nexus, a Discord AI bot. Prefers Python."

    monkeypatch.setattr(provider_manager, "ask", fake_ask)

    make_turns(user, 2)  # 4 rows = the interval

    summary = asyncio.run(memory_summary.summarize_now(user))

    assert summary.startswith("The user is building Nexus")
    assert len(calls) == 1

    # The request merged instructions plus the transcript.
    sent = "\n".join(part["content"] for part in calls[0])
    assert "NEWER CONVERSATION TO COMPRESS" in sent
    assert "message number 0 about my project" in sent

    stored = get_summary(user)

    assert stored["turns"] == 4
    assert stored["last_id"] > 0

    # Nothing new since the watermark: no further provider calls.
    assert asyncio.run(memory_summary.summarize_now(user)) is None
    assert len(calls) == 1


def test_summarize_merges_the_old_summary(monkeypatch):
    from ai import memory_summary
    from ai.provider_manager import provider_manager
    from database.memory import pending_turns, save_summary
    from utils.settings import settings

    user = 700_006

    monkeypatch.setattr(settings, "memory_summarization", True)
    monkeypatch.setattr(settings, "memory_summary_interval", 2)

    rows, max_id = pending_turns(user)
    save_summary(user, "Old note: they use Arch.", last_id=max_id, turns=2)

    make_turns(user, 1)  # 2 new rows

    async def fake_ask(user_id, conversation, **kwargs):
        sent = "\n".join(part["content"] for part in conversation)

        assert "Old note: they use Arch." in sent

        return "They use Arch and are building Nexus."

    monkeypatch.setattr(provider_manager, "ask", fake_ask)

    summary = asyncio.run(memory_summary.summarize_now(user))

    assert summary == "They use Arch and are building Nexus."


def test_summarize_respects_switch_interval_and_cap(monkeypatch):
    from ai import memory_summary
    from ai.provider_manager import provider_manager
    from database.memory import get_summary
    from utils.settings import settings

    user = 700_007

    calls = []

    async def fake_ask(user_id, conversation, **kwargs):
        calls.append(True)

        return "x" * 500

    monkeypatch.setattr(provider_manager, "ask", fake_ask)

    make_turns(user, 3)

    # Disabled: nothing happens.
    monkeypatch.setattr(settings, "memory_summarization", False)

    assert asyncio.run(memory_summary.summarize_now(user)) is None
    assert calls == []

    # Enabled but below the interval: still nothing.
    monkeypatch.setattr(settings, "memory_summarization", True)
    monkeypatch.setattr(settings, "memory_summary_interval", 50)

    assert asyncio.run(memory_summary.summarize_now(user)) is None
    assert calls == []

    # Past the interval: runs, and the stored summary respects the cap.
    monkeypatch.setattr(settings, "memory_summary_interval", 2)
    monkeypatch.setattr(settings, "memory_summary_max_chars", 20)

    summary = asyncio.run(memory_summary.summarize_now(user))

    assert len(summary) <= 20
    assert len(get_summary(user)["summary"]) <= 20
    assert calls == [True]


def test_clear_memory_wipes_summary_too():
    from database.memory import clear_memory, get_summary, memory_stats, save_summary

    user = 700_008

    make_turns(user, 1)
    save_summary(user, "a note", last_id=1, turns=2)

    clear_memory(user)

    assert get_summary(user) is None
    assert memory_stats(user)["turns"] == 0
