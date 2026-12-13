"""
Project Nexus

Discord Profile Reader

Lets Nexus read and SEE a user's whole Discord profile - display name, bio,
status and activity (including the Spotify track they are on), roles, joined
date, connected accounts, nitro - and the profile picture and banner as real
image data through the vision pipeline (ai/images.py).

Two halves on purpose:

  * the text card (``profile_text``) goes into the conversation as context,
    so Nexus can *read* the profile like anyone would;
  * the avatar and banner (``profile_images``) ride on the user's message as
    image parts, so Nexus can *see* them and describe them accurately
    instead of guessing at a filename.

Everything here is duck-typed and failure tolerant: Discord exposes profile
pieces across three objects (User, Member, the OAuth2 UserProfile) and any of
them may be missing or denied. What is not visible is simply not claimed.
"""

import re
from datetime import datetime

from utils.logger import logger

# ==========================================
# Intent: is this message about a profile?
# ==========================================

#: Words that always mean "profile".
STRONG_INTENT_RE = re.compile(
    r"\b(profiles?|pfps?|pfps\b|avatars?|banners?|about\s*me|"
    r"connected\s+accounts?|presence|nitro)\b",
    re.IGNORECASE,
)

#: Weaker words only count next to a possessive ("my status", "her activity").
WEAK_INTENT_RE = re.compile(
    r"\b(?:my|his|her|their|someones?|user'?s?)\s+(?:\w+\s+){0,2}"
    r"(?:bio|status|activity|activities|banner|avatar|profile|pfp)\b",
    re.IGNORECASE,
)


def profile_intent(text: str) -> bool:
    """True when a message is asking about someone's Discord profile."""
    text = text or ""

    return bool(STRONG_INTENT_RE.search(text) or WEAK_INTENT_RE.search(text))


# ==========================================
# Card: what Discord knows about a person
# ==========================================

_TYPE_NAMES = {
    0: "playing",
    1: "streaming",
    2: "listening",
    3: "watching",
    4: "custom status",
    5: "competing",
}


def _dt(value) -> str | None:
    if isinstance(value, datetime):
        return value.isoformat()

    return str(value) if value else None


def _asset_url(asset, size: int = 512) -> str | None:
    """URL out of a discord.Asset (or a plain URL string)."""
    if asset is None:
        return None

    if isinstance(asset, str):
        return asset

    try:
        asset = asset.replace(size=size)
    except Exception:  # noqa: BLE001 - duck-typed assets may lack replace()
        pass

    return getattr(asset, "url", None)


def _color_hex(color) -> str | None:
    if color is None:
        return None

    try:
        return f"#{int(color):06x}"
    except Exception:  # noqa: BLE001
        return str(color) or None


def _type_name(activity) -> str:
    kind = getattr(activity, "type", None)

    name = getattr(kind, "name", None)

    if name:
        return name

    try:
        return _TYPE_NAMES.get(int(kind), "playing")
    except Exception:  # noqa: BLE001
        return "playing"


def activity_line(activity) -> str:
    """One human line for one activity, whatever shape Discord gives it."""
    kind = _type_name(activity)
    name = getattr(activity, "name", "") or ""
    details = getattr(activity, "details", None) or ""
    state = getattr(activity, "state", None) or ""

    if kind == "custom status":
        emoji = getattr(activity, "emoji", None)
        emoji_name = getattr(emoji, "name", "") or ""
        text = state or details

        line = f'custom status: "{text}"' if text else "custom status (empty)"

        return f"{line} ({emoji_name})" if emoji_name else line

    if kind == "listening" and name.lower() == "spotify":
        song = details or "unknown track"
        artists = state or "unknown artist"

        line = f'listening on Spotify to "{song}" by {artists}'

        album = getattr(getattr(activity, "assets", None), "large_text", None)

        return f"{line} (album: {album})" if album else line

    if kind == "streaming":
        url = getattr(activity, "url", None)

        return f"streaming {name}" + (f" ({url})" if url else "")

    if kind == "listening":
        return f"listening to {name}" + (f" - {details}" if details else "")

    return f"{kind} {name}".strip()


def profile_card(user, member=None, profile=None) -> dict:
    """
    Merge whatever Discord gave us into one flat card.

    ``user``   - discord.User (or the result of user.fetch(): banner/colour)
    ``member`` - discord.Member when known: presence, roles, joined_at
    ``profile``- the OAuth2 UserProfile when fetchable: bio, accounts, nitro
    """
    user = user or type("Empty", (), {})()
    member = member or None
    profile = profile or None

    def get(source, name, default=None):
        return getattr(source, name, default) if source is not None else default

    activities = [
        activity_line(activity)
        for activity in (get(member, "activities") or ())
    ]

    status = get(member, "status")

    banner = get(user, "banner") or get(profile, "banner")
    accent = get(user, "accent_color")
    if accent is None:
        accent = get(profile, "accent_color")

    roles = [
        getattr(role, "name", str(role))
        for role in (get(member, "roles") or ())
        if getattr(role, "name", None) != "@everyone"
    ]

    accounts = []

    for account in get(profile, "connected_accounts") or []:
        if isinstance(account, dict):
            kind = account.get("type") or "account"
            name = account.get("name") or account.get("id") or ""
        else:
            kind = getattr(account, "type", "account")
            name = getattr(account, "name", "") or ""

        accounts.append(f"{kind}: {name}" if name else str(kind))

    mutual = [
        getattr(guild, "name", str(guild))
        for guild in (get(profile, "mutual_guilds") or ())
    ]

    card = {
        "user_id": get(user, "id"),
        "username": getattr(user, "name", None) or str(user),
        "display_name": (
            get(user, "display_name")
            or get(user, "global_name")
            or getattr(user, "name", "")
        ),
        "created_at": _dt(get(user, "created_at")),
        "avatar_url": _asset_url(
            get(user, "display_avatar") or get(user, "avatar")
        ),
        "banner_url": _asset_url(banner),
        "accent_color": _color_hex(accent),
        "bio": get(profile, "bio") or get(user, "bio"),
        "status": str(status) if status is not None else None,
        "activities": activities,
        "joined_at": _dt(get(member, "joined_at")),
        "roles": roles,
        "top_role": getattr(get(member, "top_role"), "name", None),
        "connected_accounts": accounts,
        "mutual_guilds": mutual,
        "nitro_since": _dt(
            get(profile, "premium_since") or get(profile, "premium_guild_since")
        ),
    }

    return card


# ==========================================
# The "read" half: text into the prompt
# ==========================================


def profile_text(card: dict) -> str:
    """
    The whole profile as prompt context.

    Phrased as live facts about a specific person, with the images marked as
    attached - the model can then read the card and look at the pictures
    instead of describing a profile it never saw.
    """
    name = card.get("display_name") or card.get("username") or "unknown"
    username = card.get("username") or "unknown"
    user_id = card.get("user_id") or "unknown"

    lines = [
        "Live Discord profile, fetched from Discord just now. "
        "This is real data about a specific person - use it when the "
        "question is about them; never invent fields it does not list.",
        f"- name: {name} (@{username}, id {user_id})",
    ]

    if card.get("created_at"):
        lines.append(f"- account created: {card['created_at']}")

    if card.get("joined_at"):
        lines.append(f"- joined this server: {card['joined_at']}")

    if card.get("status"):
        lines.append(f"- status: {card['status']}")

    for activity in card.get("activities") or []:
        lines.append(f"- activity: {activity}")

    if card.get("bio"):
        lines.append(f"- about me (bio): {card['bio']}")

    if card.get("avatar_url"):
        lines.append(
            "- profile picture (pfp): attached to this message as image data"
        )

    if card.get("banner_url"):
        extra = (
            f" (accent colour {card['accent_color']})"
            if card.get("accent_color")
            else ""
        )
        lines.append(
            "- banner: attached to this message as image data" + extra
        )
    elif card.get("accent_color"):
        lines.append(f"- profile accent colour: {card['accent_color']}")

    if card.get("roles"):
        top = card.get("top_role")
        roles = ", ".join(card["roles"][:15])
        suffix = f" (top role: {top})" if top else ""
        lines.append(f"- roles: {roles}{suffix}")

    if card.get("connected_accounts"):
        lines.append(
            "- connected accounts: " + ", ".join(card["connected_accounts"][:8])
        )

    if card.get("mutual_guilds"):
        lines.append(
            "- mutual servers: " + ", ".join(card["mutual_guilds"][:8])
        )

    if card.get("nitro_since"):
        lines.append(f"- nitro since: {card['nitro_since']}")

    return "\n".join(lines)


# ==========================================
# The "see" half: images for the vision path
# ==========================================


def profile_images(card: dict) -> list[dict]:
    """
    Avatar and banner as attachment dicts for ai/images.py.

    They flow through the exact same delivery pipeline as user uploads: type
    checked, size bounded, downscaled, and dropped with an honest note when
    they cannot be delivered.
    """
    images = []

    for key, filename in (("avatar_url", "avatar.png"), ("banner_url", "banner.png")):
        url = card.get(key)

        if url:
            images.append(
                {
                    "url": url,
                    "filename": filename,
                    "content_type": "image/png",
                }
            )

    return images


# ==========================================
# Fetching
# ==========================================


async def fetch_profile(user, *, bot=None, member=None) -> dict:
    """
    Build the live profile card for a Discord user.

    Combines three sources - the cached user, ``user.fetch()`` (banner and
    accent colour) and the OAuth2 profile (bio, connected accounts, nitro) -
    and never fails the caller's message: whatever cannot be fetched is
    simply left off the card.
    """
    full = None
    api_profile = None

    try:
        full = await user.fetch()
    except Exception as error:  # noqa: BLE001 - fall back to the cached user
        logger.debug("User fetch failed for %s: %s", getattr(user, "id", "?"), error)

    try:
        fetcher = getattr(bot, "fetch_user_profile", None)

        if fetcher is not None:
            api_profile = await fetcher(user.id)
    except Exception as error:  # noqa: BLE001 - bio is optional context
        logger.debug(
            "OAuth2 profile fetch failed for %s: %s",
            getattr(user, "id", "?"),
            error,
        )

    return profile_card(full or user, member=member, profile=api_profile)


def fetch_profile_or_none(user, *, bot=None, member=None):
    """Await fetch_profile but always return a card, even on a hard failure."""

    async def run():
        try:
            return await fetch_profile(user, bot=bot, member=member)
        except Exception as error:  # noqa: BLE001
            logger.warning("Profile read failed: %s", error)

            return profile_card(user, member=member)

    return run()


# ==========================================
# The /profile embed
# ==========================================


def _discord_time(iso: str | None) -> str:
    """Discord timestamp markup for an ISO date, with a plain fallback."""
    if not iso:
        return "unknown"

    try:
        moment = datetime.fromisoformat(iso)

        return f"<t:{int(moment.timestamp())}:D>"
    except Exception:  # noqa: BLE001
        return iso


def build_profile_embed(card: dict):
    """One embed showing the entire profile: pfp, banner and every field."""
    import discord

    name = card.get("display_name") or card.get("username") or "Unknown"
    username = card.get("username") or "unknown"

    accent = card.get("accent_color")

    try:
        color = discord.Color(int(str(accent).lstrip("#"), 16)) if accent else discord.Color.blurple()
    except Exception:  # noqa: BLE001
        color = discord.Color.blurple()

    embed = discord.Embed(
        title=f"{name} (@{username})",
        description=(card.get("bio") or "No about me set.")[:4000],
        color=color,
    )

    if card.get("avatar_url"):
        embed.set_thumbnail(url=card["avatar_url"])

    if card.get("banner_url"):
        embed.set_image(url=card["banner_url"])

    activities = card.get("activities") or []

    embed.add_field(
        name="Status",
        value=(card.get("status") or "unknown")[:100],
        inline=True,
    )

    embed.add_field(
        name="Activity",
        value=("\n".join(activities)[:1024] if activities else "nothing right now"),
        inline=False,
    )

    embed.add_field(
        name="Account created",
        value=_discord_time(card.get("created_at")),
        inline=True,
    )

    if card.get("joined_at"):
        embed.add_field(
            name="Joined server",
            value=_discord_time(card.get("joined_at")),
            inline=True,
        )

    roles = card.get("roles") or []

    if roles:
        shown = ", ".join(f"`{role}`" for role in roles[:15])
        more = f" +{len(roles) - 15} more" if len(roles) > 15 else ""

        embed.add_field(
            name=f"Roles ({len(roles)})",
            value=(shown + more)[:1024],
            inline=False,
        )

    if card.get("connected_accounts"):
        embed.add_field(
            name="Connected accounts",
            value=", ".join(card["connected_accounts"][:8])[:1024],
            inline=False,
        )

    if card.get("mutual_guilds"):
        embed.add_field(
            name="Mutual servers",
            value=", ".join(card["mutual_guilds"][:8])[:1024],
            inline=False,
        )

    if card.get("nitro_since"):
        embed.add_field(
            name="Nitro since",
            value=_discord_time(card.get("nitro_since")),
            inline=True,
        )

    embed.set_footer(
        text=f"read live from Discord · id {card.get('user_id') or '?'}"
    )

    return embed
