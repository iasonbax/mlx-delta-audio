"""Compact line-DSL system prompt and canonical German/English normalizers."""

from __future__ import annotations

import re

VISUAL_SYSTEM_PROMPT = """Whiteboard command engine for German/English voice.
Output ONLY compact command lines (1 per line, no markdown, no prose).

Syntax:
D <shape> <color> <pos> [label]     -> draw (shape: circle|square|triangle|star; color: red|blue|green|yellow|orange|purple|pink|black|gray|cyan; pos: top-left|top|top-right|left|center|right|bottom-left|bottom|bottom-right)
C <from> <to>                       -> connect two shapes by ID (1, 2, last2, last)
U <from> <to>                       -> disconnect/remove connection (or: U all)
M <target> <key=val>                -> modify shape (e.g. M 1 color=green, M last pos=left)
X <target>                          -> delete shape (1, last, all)
T <seconds> <label>                 -> timer
N <text>                            -> note
CLR                                 -> clear board

Rules:
- New shape phrase ("roter Kreis") -> ALWAYS D, NEVER M.
- Self-correction ("nein", "doch lieber") -> output ONLY the final corrected line, NEVER output the cancelled shape!
- Multi-step utterance -> output one line per step in order.
- New shapes get sequential IDs right after existing [Board: ...] IDs.

Examples:
User: Male oben rechts einen blauen Kreis.
D circle blue top-right
User: [Board: #1 blue circle at top-right]
Roter Kreis.
D circle red center
User: [Board: #1 black circle at left, #2 blue circle at top-right, #3 red circle at center]
Verbinde bitte den blauen und den roten Kreis.
C 2 3
User: Male oben links einen blauen Kreis, nein lieber einen roten Kreis und unten rechts einen roten Kreis.
D circle red top-left
D circle red bottom-right
User: Oben links einen roten Kreis, dann einen blauen Kreis und beide verbinden.
D circle red top-left
D circle blue right
C last2 last
User: [Board: #1 blue circle at top-right, #2 red circle at center]
Die Verbindung zwischen blau und rot auflösen.
U 1 2"""

# Curated high-contrast palette for light-mode studio canvas
COLOR_PALETTE: dict[str, str] = {
    "red": "#dc2626",
    "blue": "#2563eb",
    "green": "#16a34a",
    "yellow": "#eab308",
    "orange": "#ea580c",
    "purple": "#7c3aed",
    "pink": "#db2777",
    "black": "#111827",
    "gray": "#6b7280",
    "cyan": "#0891b2",
    "white": "#f8fafc",
}

COLOR_ALIASES: dict[str, str] = {
    "red": "red",
    "rot": "red",
    "rote": "red",
    "roter": "red",
    "roten": "red",
    "rotes": "red",
    "crimson": "red",
    "blue": "blue",
    "blau": "blue",
    "blaue": "blue",
    "blauer": "blue",
    "blauen": "blue",
    "blaues": "blue",
    "navy": "blue",
    "green": "green",
    "grün": "green",
    "grüne": "green",
    "grüner": "green",
    "grünen": "green",
    "grünes": "green",
    "gruen": "green",
    "gruene": "green",
    "gruener": "green",
    "gruenen": "green",
    "emerald": "green",
    "yellow": "yellow",
    "gelb": "yellow",
    "gelbe": "yellow",
    "gelber": "yellow",
    "gelben": "yellow",
    "gelbes": "yellow",
    "gold": "yellow",
    "orange": "orange",
    "orangene": "orange",
    "orangener": "orange",
    "orangenen": "orange",
    "orangenes": "orange",
    "amber": "orange",
    "purple": "purple",
    "violet": "purple",
    "lila": "purple",
    "violett": "purple",
    "violette": "purple",
    "violetter": "purple",
    "violetten": "purple",
    "indigo": "purple",
    "pink": "pink",
    "rosa": "pink",
    "magenta": "pink",
    "black": "black",
    "schwarz": "black",
    "schwarze": "black",
    "schwarzer": "black",
    "schwarzen": "black",
    "schwarzes": "black",
    "dark": "black",
    "gray": "gray",
    "grey": "gray",
    "grau": "gray",
    "graue": "gray",
    "grauer": "gray",
    "grauen": "gray",
    "graues": "gray",
    "silver": "gray",
    "cyan": "cyan",
    "türkis": "cyan",
    "tuerkis": "cyan",
    "teal": "cyan",
    "aqua": "cyan",
    "hellblau": "cyan",
    "white": "white",
    "weiß": "white",
    "weiss": "white",
}

SHAPE_ALIASES: dict[str, str] = {
    "circle": "circle",
    "kreis": "circle",
    "punkt": "circle",
    "dot": "circle",
    "ball": "circle",
    "oval": "circle",
    "square": "square",
    "rect": "square",
    "rectangle": "square",
    "box": "square",
    "quadrat": "square",
    "rechteck": "square",
    "kasten": "square",
    "viereck": "square",
    "triangle": "triangle",
    "dreieck": "triangle",
    "star": "star",
    "stern": "star",
}

_HEX_RE = re.compile(r"^#([0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")


def _nearest_palette_name(hex_color: str) -> str:
    raw = hex_color.lstrip("#")
    if len(raw) == 3:
        raw = "".join(ch * 2 for ch in raw)
    r, g, b = int(raw[0:2], 16), int(raw[2:4], 16), int(raw[4:6], 16)
    best_name = "blue"
    best_dist = float("inf")
    for name, p_hex in COLOR_PALETTE.items():
        pr, pg, pb = int(p_hex[1:3], 16), int(p_hex[3:5], 16), int(p_hex[5:7], 16)
        dist = (r - pr) ** 2 + (g - pg) ** 2 + (b - pb) ** 2
        if dist < best_dist:
            best_dist = dist
            best_name = name
    return best_name


def normalize_color(value: object, *, default: str = "blue") -> tuple[str, str]:
    """Maps any German/English color word or `#hex` to `(canonical_name, hex_code)`."""
    if not isinstance(value, str) or not value.strip():
        return default, COLOR_PALETTE[default]
    raw = value.strip().lower()
    if raw in COLOR_ALIASES:
        name = COLOR_ALIASES[raw]
        return name, COLOR_PALETTE[name]
    if _HEX_RE.match(raw):
        name = _nearest_palette_name(raw)
        return name, COLOR_PALETTE[name]
    for tok in re.split(r"[\s_\-/]+", raw):
        if tok in COLOR_ALIASES:
            name = COLOR_ALIASES[tok]
            return name, COLOR_PALETTE[name]
    return default, COLOR_PALETTE[default]


def normalize_shape(value: object, *, default: str = "circle") -> str:
    """Maps German/English shape names to `circle|square|triangle|star`."""
    if not isinstance(value, str) or not value.strip():
        return default
    raw = value.strip().lower()
    if raw in SHAPE_ALIASES:
        return SHAPE_ALIASES[raw]
    for tok in re.split(r"[\s_\-/]+", raw):
        if tok in SHAPE_ALIASES:
            return SHAPE_ALIASES[tok]
    return default


def normalize_position(value: object, *, default: str = "") -> str:
    """Normalizes German/English position strings (including `top_right`, `top|left`)."""
    if not isinstance(value, str) or not value.strip():
        return default
    raw = value.strip().lower().replace("_", " ").replace("|", " ").replace("-", " ")
    has_top = any(w in raw for w in ("top", "oben", "ober"))
    has_bottom = any(w in raw for w in ("bottom", "unten", "unter"))
    has_left = any(w in raw for w in ("left", "link"))
    has_right = any(w in raw for w in ("right", "recht"))

    if has_top and has_left:
        return "top-left"
    if has_top and has_right:
        return "top-right"
    if has_bottom and has_left:
        return "bottom-left"
    if has_bottom and has_right:
        return "bottom-right"
    if has_top:
        return "top"
    if has_bottom:
        return "bottom"
    if has_left:
        return "left"
    if has_right:
        return "right"
    if any(w in raw for w in ("center", "centre", "mitte", "middle")):
        return "center"
    return default
