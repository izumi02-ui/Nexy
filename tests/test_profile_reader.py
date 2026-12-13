"""
Profile reading: Nexus can read the whole Discord profile as text and see
the pfp/banner as real image data - and only when the message is actually
about a profile.
"""

from datetime import datetime, timezone
from types import SimpleNamespace

from utils.discord_profile import (
    activity_line,
    build_profile_embed,
    profile_card,
    profile_images,
    profile_intent,
    profile_text,
)


def asset(url):
    return SimpleNamespace(
        url=url,
        replace=lambda **kwargs: SimpleNamespace(url=url),
    )


def make_user(**overrides):
    values = dict(
        id=123456789,
        name="izumi",
        global_name="Izumi",
        display_name="Izumi",
        created_at=datetime(2021, 3, 12, tzinfo=timezone.utc),
        display_avatar=asset("https://cdn.example/avatars/a.png"),
        banner=asset("https://cdn.example/banners/b.png"),
        accent_color=0xFF5733,
    )
    values.update(overrides)

    return SimpleNamespace(**values)


def make_member(**overrides):
    spotify = SimpleNamespace(
        type=2,
        name="Spotify",
        details="Blinding Lights",
        state="The Weeknd",
        assets=SimpleNamespace(large_text="After Hours"),
    )

    playing = SimpleNamespace(
        type=0,
        name="Minecraft",
        details=None,
        state=None,
    )

    custom = SimpleNamespace(
        type=4,
        name=None,
        state="feeling lazy",
        details=None,
        emoji=SimpleNamespace(name="\U0001f319"),
    )

    values = dict(
        status="dnd",
        activities=[custom, spotify, playing],
        joined_at=datetime(2022, 5, 1, tzinfo=timezone.utc),
        roles=[
            SimpleNamespace(name="@everyone"),
            SimpleNamespace(name="Admin"),
            SimpleNamespace(name="DJ"),
        ],
        top_role=SimpleNamespace(name="Admin"),
    )
    values.update(overrides)

    return SimpleNamespace(**values)


def make_api_profile(**overrides):
    values = dict(
        bio="builder of things",
        connected_accounts=[
            {"type": "github", "name": "izumi02-ui", "verified": True}
        ],
        mutual_guilds=[SimpleNamespace(name="Nexus HQ")],
        premium_since=datetime(2023, 1, 1, tzinfo=timezone.utc),
        banner=None,
        accent_color=None,
    )
    values.update(overrides)

    return SimpleNamespace(**values)


# ==========================================
# Intent
# ==========================================


def test_profile_intent_detects_profile_questions():
    for text in (
        "what's my profile?",
        "check my pfp",
        "describe my banner please",
        "what does my avatar look like",
        "read my bio",
        "what's in my about me",
        "do I have nitro?",
        "what connected accounts do I have?",
        "who is @Bob? check his profile",
        "what is her activity right now",
        "is my status showing online",
    ):
        assert profile_intent(text), text


def test_profile_intent_ignores_unrelated_chat():
    for text in (
        "what's the weather in Delhi?",
        "solve 2x + 5 = 17",
        "explain photosynthesis",
        "what is the status of my order?",
        "write a function to sort a list",
    ):
        assert not profile_intent(text), text


# ==========================================
# The card
# ==========================================


def test_profile_card_reads_activity_bio_and_images():
    card = profile_card(
        make_user(),
        member=make_member(),
        profile=make_api_profile(),
    )

    assert card["display_name"] == "Izumi"
    assert card["username"] == "izumi"
    assert card["avatar_url"] == "https://cdn.example/avatars/a.png"
    assert card["banner_url"] == "https://cdn.example/banners/b.png"
    assert card["accent_color"] == "#ff5733"
    assert card["bio"] == "builder of things"
    assert card["status"] == "dnd"
    assert card["joined_at"] is not None
    assert card["roles"] == ["Admin", "DJ"]
    assert card["top_role"] == "Admin"
    assert card["connected_accounts"] == ["github: izumi02-ui"]
    assert card["nitro_since"] is not None

    assert card["activities"] == [
        'custom status: "feeling lazy" (\U0001f319)',
        'listening on Spotify to "Blinding Lights" by The Weeknd '
        "(album: After Hours)",
        "playing Minecraft",
    ]


def test_profile_card_tolerates_missing_pieces():
    card = profile_card(
        make_user(banner=None, accent_color=None),
        member=None,
        profile=None,
    )

    assert card["avatar_url"] == "https://cdn.example/avatars/a.png"
    assert card["banner_url"] is None
    assert card["bio"] is None
    assert card["activities"] == []
    assert card["roles"] == []

    images = profile_images(card)

    assert [entry["filename"] for entry in images] == ["avatar.png"]


def test_activity_line_handles_streaming_and_watching():
    streaming = SimpleNamespace(
        type=1,
        name="Valorant",
        url="https://twitch.tv/x",
        details="ranked",
        state=None,
    )

    watching = SimpleNamespace(type=3, name="YouTube", details=None, state=None)

    assert activity_line(streaming) == "streaming Valorant (https://twitch.tv/x)"
    assert activity_line(watching) == "watching YouTube"


# ==========================================
# The read half (text) and see half (images)
# ==========================================


def test_profile_text_lists_the_whole_profile():
    card = profile_card(
        make_user(),
        member=make_member(),
        profile=make_api_profile(),
    )

    text = profile_text(card)

    assert "Izumi (@izumi" in text
    assert "about me (bio): builder of things" in text
    assert 'listening on Spotify to "Blinding Lights" by The Weeknd' in text
    assert 'custom status: "feeling lazy"' in text
    assert "github: izumi02-ui" in text
    assert "Nexus HQ" in text
    assert "status: dnd" in text
    assert "Admin, DJ" in text
    assert "accent colour #ff5733" in text

    # Both images are marked as attached to the message itself.
    assert text.count("attached to this message as image data") == 2


def test_profile_images_are_vision_ready():
    from ai.images import is_image

    card = profile_card(
        make_user(),
        member=make_member(),
        profile=make_api_profile(),
    )

    images = profile_images(card)

    assert [entry["filename"] for entry in images] == ["avatar.png", "banner.png"]
    assert all(is_image(entry) for entry in images)
    assert images[0]["url"].endswith("a.png")
    assert images[1]["url"].endswith("b.png")


# ==========================================
# The /profile embed
# ==========================================


def test_profile_embed_shows_pfp_and_banner():
    card = profile_card(
        make_user(),
        member=make_member(),
        profile=make_api_profile(),
    )

    embed = build_profile_embed(card)

    assert embed.title == "Izumi (@izumi)"
    assert embed.description == "builder of things"
    assert embed.thumbnail.url == "https://cdn.example/avatars/a.png"
    assert embed.image.url == "https://cdn.example/banners/b.png"
    assert embed.footer.text.startswith("read live from Discord")

    field_names = [field.name for field in embed.fields]

    assert "Status" in field_names
    assert "Activity" in field_names
    assert "Account created" in field_names
    assert "Joined server" in field_names
    assert "Roles (2)" in field_names
    assert "Connected accounts" in field_names
    assert "Mutual servers" in field_names
    assert "Nitro since" in field_names

    activity = next(f for f in embed.fields if f.name == "Activity")

    assert "Blinding Lights" in activity.value


def test_profile_embed_handles_a_bare_profile():
    card = profile_card(make_user(banner=None, accent_color=None))

    embed = build_profile_embed(card)

    assert embed.description == "No about me set."
    assert embed.image.url is None
    assert embed.thumbnail.url == "https://cdn.example/avatars/a.png"
