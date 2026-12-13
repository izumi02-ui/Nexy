"""
Automatic memory: Nexy remembers from ordinary conversation - no command,
no "remember that ..." needed - the way ChatGPT-style memory works.

The rules engine catches templated phrases; the model-assisted pass catches
everything else about the user. A cheap first-person gate keeps the cost on
personal chat only, and deliberate memory management (/remember-style
directives, corrections, forgets) never triggers a second call.
"""

import asyncio


LONG_PERSONAL = (
    "ugh I finally finished my ecommerce project today after weeks of "
    "grinding on the checkout flow"
)


def test_looks_personal_gate():
    from ai.memory_extractor import looks_personal

    for text in (
        "I got a new job at Google",
        "my dog is called Max",
        "we're building an ecommerce app together",
        "me and my friends are going to Goa next month",
        "I've been learning Rust lately",
    ):
        assert looks_personal(text), text

    for text in (
        "what's the capital of France?",
        "solve 2x + 3 = 7",
        "who won the world cup in 2018?",
        "translate hello to French",
        "explain quantum entanglement",
    ):
        assert not looks_personal(text), text


def test_auto_extraction_schedules_for_personal_chat(monkeypatch):
    from ai.memory_extractor import memory_extractor
    from utils.settings import settings

    monkeypatch.setattr(settings, "memory_llm_extraction", True)

    calls = []

    monkeypatch.setattr(
        memory_extractor,
        "_schedule_llm",
        lambda user_id, text, response: calls.append(text),
    )

    memory_extractor.extract(800_001, LONG_PERSONAL, "nice, congrats!")

    assert len(calls) == 1
    assert "ecommerce" in calls[0]

    # A world question is never personal: no call.
    memory_extractor.extract(
        800_001,
        "what is the capital of France and what is its population?",
        "Paris, about 2.1 million.",
    )

    assert len(calls) == 1


def test_auto_extraction_respects_the_off_switch(monkeypatch):
    from ai.memory_extractor import memory_extractor
    from utils.settings import settings

    monkeypatch.setattr(settings, "memory_llm_extraction", False)

    calls = []

    monkeypatch.setattr(
        memory_extractor,
        "_schedule_llm",
        lambda user_id, text, response: calls.append(text),
    )

    memory_extractor.extract(800_002, LONG_PERSONAL, "")

    assert calls == []


def test_deliberate_memory_management_skips_the_call(monkeypatch):
    """A directive, correction or forget already handled it - no extra call."""
    from ai.memory_extractor import memory_extractor
    from utils.settings import settings

    monkeypatch.setattr(settings, "memory_llm_extraction", True)

    calls = []

    monkeypatch.setattr(
        memory_extractor,
        "_schedule_llm",
        lambda user_id, text, response: calls.append(text),
    )

    memory_extractor.extract(
        800_003,
        "remember that my wifi password is hunter two forever",
        "got it",
    )

    memory_extractor.extract(800_003, "actually my name is Rohit, not Roy", "noted")

    memory_extractor.extract(800_003, "forget about the wifi password thing", "done")

    assert calls == []


def test_rules_do_not_block_the_model_pass(monkeypatch):
    """One fuzzy rule hit should not hide the second fact in the sentence."""
    from ai.memory_extractor import memory_extractor
    from utils.settings import settings

    monkeypatch.setattr(settings, "memory_llm_extraction", True)

    calls = []

    monkeypatch.setattr(
        memory_extractor,
        "_schedule_llm",
        lambda user_id, text, response: calls.append(text),
    )

    memory_extractor.extract(
        800_004,
        "I like pizza and I'm working on a manga side project in my free time",
        "cool",
    )

    assert len(calls) == 1


def test_llm_extraction_stores_returned_facts(monkeypatch):
    from ai.memory_extractor import memory_extractor
    from ai.provider_manager import provider_manager
    from database import fact_manager

    user = 800_005

    async def fake_ask(user_id, conversation, **kwargs):
        return (
            '{"facts": [{"category": "Project", '
            '"value": "Building an ecommerce site called ShopFast"}], '
            '"forget": []}'
        )

    monkeypatch.setattr(provider_manager, "ask", fake_ask)

    asyncio.run(memory_extractor._llm_extract(user, LONG_PERSONAL, "nice"))

    facts = fact_manager.get_facts(user, limit=10)

    assert any("ShopFast" in fact for fact in facts)


def test_llm_extraction_ignores_non_json_output(monkeypatch):
    from ai.memory_extractor import memory_extractor
    from ai.provider_manager import provider_manager
    from database import fact_manager

    user = 800_006

    async def fake_ask(user_id, conversation, **kwargs):
        return "I think you like pizza! Let me remember that for you."

    monkeypatch.setattr(provider_manager, "ask", fake_ask)

    asyncio.run(memory_extractor._llm_extract(user, LONG_PERSONAL, ""))

    assert fact_manager.get_facts(user, limit=10) == []


def test_automatic_memory_is_on_by_default():
    from utils.settings import settings

    assert settings.memory_llm_extraction is True
