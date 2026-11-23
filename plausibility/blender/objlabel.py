#!/usr/bin/env python3
"""Canonical object labels for the inserted object.

BlenderKit asset names are inconsistent -- "SoccerBall", "Soccer / football ball - old
and new", "BC Golf Ball", "Mikasa Volleyball" -- which is awkward both for captions and
as a VLM conditioning string. This maps them to a single clean noun phrase while the
raw name is kept alongside for provenance.

Imported by pairgen.py (captions) and make_manifest.py (the published manifest), so it
must stay free of any bpy dependency.
"""

# ordered: first match wins, so more specific terms come first
_RULES = [
    ("bowling ball", ("bowling",)),
    ("basketball", ("basketball",)),
    ("volleyball", ("volleyball", "volley ball", "volley")),
    ("soccer ball", ("soccer", "football")),
    ("beach ball", ("beach ball", "beachball", "beach")),
    ("tennis ball", ("tennis",)),
    ("baseball", ("baseball",)),
    ("golf ball", ("golf",)),
    ("billiard ball", ("billiard", "billard", "snooker", "pool ball")),
    ("racquetball", ("racquet",)),
    ("table tennis ball", ("table tennis", "ping pong", "pingpong")),
    ("medicine ball", ("medicine ball",)),
    ("rubber ball", ("waboba", "bouncy", "rubber ball")),
    ("marble", ("marble",)),
    ("watermelon", ("watermelon",)),
    ("melon", ("melon",)),
    ("pumpkin", ("pumpkin",)),
    ("coconut", ("coconut",)),
    ("orange", ("orange",)),
    ("apple", ("apple",)),
    ("cabbage", ("cabbage",)),
    ("globe", ("globe",)),
    ("cannonball", ("cannonball", "cannon ball")),
    ("steel ball", ("bearing", "steel ball")),
    # non-ball fallbacks, for later batches
    ("toy car", ("toy car", "toy truck", "cartoon wagon", "rc car")),
    ("barrel", ("barrel", "drum", "keg")),
    ("kettle", ("kettle",)),
    ("crate", ("crate",)),
    ("box", ("box",)),
    ("tyre", ("tire", "tyre", "wheel")),
    ("bucket", ("bucket", "pail")),
    ("ball", ("ball", "sphere", "orb")),      # last resort for anything ball-shaped
]


def canonical_label(name, tags=None):
    """A clean noun phrase for the inserted object, e.g. 'soccer ball'."""
    hay = (name or "").lower()
    if tags:
        hay += " " + " ".join(str(t).lower() for t in tags)
    for label, terms in _RULES:
        if any(t in hay for t in terms):
            return label
    # nothing matched: fall back to a tidied version of the raw name
    cleaned = " ".join((name or "object").replace("/", " ").replace("_", " ").split())
    return cleaned.lower()[:40] or "object"


def article(label):
    return "an" if label[:1] in "aeiou" else "a"


if __name__ == "__main__":
    for n in ("SoccerBall", "Soccer / football ball - old and new", "BC Golf Ball",
              "Mikasa Volleyball", "Beach Ball", "Bowling Ball", "Watermelon",
              "Orange fruit", "Wilson Volleyball", "BasketBall", "Weird Thing 9000"):
        print(f"{n!r:42s} -> {canonical_label(n)!r}")
