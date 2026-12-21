"""Single-source-of-truth whiteboard state, command parser, and smart reference resolution."""

from __future__ import annotations

import copy
import json
import math
import re
import time
from dataclasses import dataclass, field
from typing import Any

from .prompts import (
    COLOR_ALIASES,
    SHAPE_ALIASES,
    normalize_color,
    normalize_position,
    normalize_shape,
)

# Canonical percentage coordinates (0..100) for named board positions
POSITION_COORDS: dict[str, tuple[float, float]] = {
    "top-left": (24.0, 26.0),
    "top": (50.0, 24.0),
    "top-right": (76.0, 26.0),
    "left": (24.0, 52.0),
    "center": (50.0, 52.0),
    "right": (76.0, 52.0),
    "bottom-left": (24.0, 78.0),
    "bottom": (50.0, 78.0),
    "bottom-right": (76.0, 78.0),
}

# Fallback slot sequence when drawing multiple shapes without explicit non-colliding coords
AUTO_SLOTS: tuple[tuple[float, float], ...] = (
    (50.0, 52.0),
    (28.0, 52.0),
    (72.0, 52.0),
    (28.0, 28.0),
    (72.0, 28.0),
    (28.0, 76.0),
    (72.0, 76.0),
    (50.0, 26.0),
    (50.0, 78.0),
)


def json_response_complete(text: str) -> bool:
    """Returns True once the top-level JSON array `[...]` or object `{...}` is balanced."""
    idx_arr = text.find("[")
    idx_obj = text.find("{")
    if idx_arr == -1 and idx_obj == -1:
        return False
    if idx_arr != -1 and (idx_obj == -1 or idx_arr < idx_obj):
        start, open_ch, close_ch = idx_arr, "[", "]"
    else:
        start, open_ch, close_ch = idx_obj, "{", "}"

    depth = 0
    in_str = False
    esc = False
    for ch in text[start:]:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == open_ch:
                depth += 1
            elif ch == close_ch:
                depth -= 1
                if depth == 0:
                    return True
    return False


def _flatten_action_dicts(obj: Any) -> list[dict[str, Any]]:
    if isinstance(obj, list):
        out: list[dict[str, Any]] = []
        for item in obj:
            out.extend(_flatten_action_dicts(item))
        return out
    if isinstance(obj, dict) and "action" in obj:
        if obj.get("action") == "multi" and isinstance(obj.get("steps"), list):
            return _flatten_action_dicts(obj["steps"])
        if obj.get("action") == "reply" and isinstance(obj.get("text"), str):
            inner = obj["text"].strip()
            if inner.startswith(("{", "[")) and '"action"' in inner:
                parsed = parse_visual_commands(inner)
                if parsed and parsed[0].get("action") != "reply":
                    return parsed
        return [obj]
    return []


def _repair_json_glitches(text: str) -> str:
    """Repairs minor 2B/4B JSON token glitches such as `"arrow":true"`."""
    return re.sub(r':\s*(true|false|null)"', r":\1", text)


def _parse_dsl_line(line: str) -> dict[str, Any] | None:
    """Parses one compact command DSL line (`D`, `C`, `U`, `M`, `X`, `T`, `N`, `CLR`)."""
    s = line.strip()
    if not s or s.startswith(("#", "//", "```")):
        return None
    parts = s.split()
    op = parts[0].upper()

    if op in ("CLR", "CLEAR"):
        return {"action": "clear"}

    if op in ("D", "DRAW") and len(parts) >= 2:
        shape = normalize_shape(parts[1], default="circle")
        color = parts[2] if len(parts) >= 3 else "blue"
        pos = ""
        label_start = 3
        if len(parts) >= 4:
            cand = normalize_position(parts[3])
            if cand:
                pos = cand
                label_start = 4
            elif len(parts) >= 5 and normalize_position(f"{parts[3]} {parts[4]}"):
                pos = normalize_position(f"{parts[3]} {parts[4]}")
                label_start = 5
        label = " ".join(parts[label_start:]).strip().strip("\"'")
        cmd: dict[str, Any] = {"action": "draw", "shape": shape, "color": color, "position": pos or "center"}
        if label:
            cmd["label"] = label
        return cmd

    if op in ("C", "CONNECT") and len(parts) >= 3:
        return {"action": "connect", "from": parts[1], "to": parts[2], "arrow": True}

    if op in ("U", "UNCONNECT", "DISCONNECT"):
        if len(parts) == 2:
            return {"action": "disconnect", "from": parts[1]}
        if len(parts) >= 3:
            return {"action": "disconnect", "from": parts[1], "to": parts[2]}
        return {"action": "disconnect"}

    if op in ("M", "MODIFY") and len(parts) >= 3:
        cmd = {"action": "modify", "target": parts[1]}
        for tok in parts[2:]:
            if "=" in tok:
                k, v = tok.split("=", 1)
                k = k.strip().lower()
                v = v.strip().strip("\"'")
                if k in ("pos", "position"):
                    cmd["position"] = v
                elif k in ("color", "shape", "label", "size"):
                    cmd[k] = v
            elif tok.lower() in COLOR_ALIASES:
                cmd["color"] = tok
            elif tok.lower() in SHAPE_ALIASES:
                cmd["shape"] = tok
            elif normalize_position(tok):
                cmd["position"] = tok
        return cmd

    if op in ("X", "DEL", "DELETE") and len(parts) >= 2:
        return {"action": "delete", "target": " ".join(parts[1:])}

    if op in ("T", "TIMER") and len(parts) >= 2:
        try:
            sec = int(float(parts[1]))
        except ValueError:
            sec = 60
        label = " ".join(parts[2:]).strip().strip("\"'") or "Timer"
        return {"action": "timer", "seconds": sec, "label": label}

    if op in ("N", "NOTE") and len(parts) >= 2:
        return {"action": "note", "text": s[len(parts[0]) :].strip().strip("\"'")}

    return None


def parse_visual_commands(raw_text: str) -> list[dict[str, Any]]:
    """Parses compact DSL lines, JSON array, single object, or NDJSON into an action list."""
    cleaned = raw_text.strip()
    if "<|channel>" in cleaned:
        cleaned = re.sub(r"<\|channel>.*?<channel\|>", "", cleaned, flags=re.DOTALL).strip()
        cleaned = cleaned.replace("<channel|>", "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json|text)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()

    # 1. Try compact line-DSL first if output is not JSON-prefixed
    if cleaned and not cleaned.lstrip().startswith(("{", "[")):
        dsl_actions: list[dict[str, Any]] = []
        for line in cleaned.splitlines():
            act = _parse_dsl_line(line)
            if act is not None:
                dsl_actions.append(act)
        if dsl_actions:
            return dsl_actions

    # 2. Fallback: JSON array / object / NDJSON (with glitch repair)
    repaired = _repair_json_glitches(cleaned)
    decoder = json.JSONDecoder()
    actions: list[dict[str, Any]] = []
    pos = 0
    n = len(repaired)
    while pos < n:
        next_arr = repaired.find("[", pos)
        next_obj = repaired.find("{", pos)
        candidates = [i for i in (next_arr, next_obj) if i != -1]
        if not candidates:
            break
        start = min(candidates)
        try:
            obj, end_rel = decoder.raw_decode(repaired[start:])
            actions.extend(_flatten_action_dicts(obj))
            pos = start + end_rel
        except json.JSONDecodeError:
            pos = start + 1

    if actions:
        return actions
    return [{"action": "reply", "text": cleaned or "(keine Ausgabe)"}]


def extract_completed_actions(partial_text: str) -> list[dict[str, Any]]:
    """Extracts every complete DSL line (terminated by `\\n`) or complete `{...}` JSON object."""
    stripped = partial_text.lstrip()
    if stripped and not stripped.startswith(("{", "[")):
        # Only parse lines already terminated by newline so partial tokens never render mid-word
        if "\n" not in partial_text:
            return []
        complete_part = partial_text.rsplit("\n", 1)[0]
        out: list[dict[str, Any]] = []
        for line in complete_part.splitlines():
            act = _parse_dsl_line(line)
            if act is not None:
                out.append(act)
        return out

    cleaned = _repair_json_glitches(partial_text)
    decoder = json.JSONDecoder()
    actions: list[dict[str, Any]] = []
    pos = 0
    n = len(cleaned)
    while pos < n:
        start = cleaned.find("{", pos)
        if start == -1:
            break
        try:
            obj, end_rel = decoder.raw_decode(cleaned[start:])
            actions.extend(_flatten_action_dicts(obj))
            pos = start + end_rel
        except json.JSONDecodeError:
            break
    return actions


@dataclass
class ShapeItem:
    id: int
    uid: str
    shape: str
    color_name: str
    color: str
    position: str
    x: float
    y: float
    size: int = 84
    label: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "uid": self.uid,
            "shape": self.shape,
            "color_name": self.color_name,
            "color": self.color,
            "position": self.position,
            "x": round(self.x, 1),
            "y": round(self.y, 1),
            "size": self.size,
            "label": self.label,
        }


@dataclass
class ConnectorItem:
    from_uid: str
    to_uid: str
    arrow: bool = True
    label: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "from_uid": self.from_uid,
            "to_uid": self.to_uid,
            "arrow": self.arrow,
            "label": self.label,
        }


@dataclass
class BoardState:
    """Canonical whiteboard state shared between the LLM prompt context and Konva canvas."""

    shapes: list[ShapeItem] = field(default_factory=list)
    connectors: list[ConnectorItem] = field(default_factory=list)
    cards: list[dict[str, Any]] = field(default_factory=list)
    recent_turns: list[str] = field(default_factory=list)
    bg: str = "#f8f9fa"
    next_id: int = 1

    def clone(self) -> BoardState:
        return copy.deepcopy(self)

    def clear(self) -> None:
        self.shapes.clear()
        self.connectors.clear()
        self.cards.clear()
        self.recent_turns.clear()
        self.bg = "#f8f9fa"
        self.next_id = 1

    def record_turn_note(self, text: str) -> None:
        cleaned = " ".join(text.strip().split())
        if cleaned:
            self.recent_turns.append(cleaned)
            if len(self.recent_turns) > 3:
                self.recent_turns = self.recent_turns[-3:]

    def to_dict(self) -> dict[str, Any]:
        return {
            "bg": self.bg,
            "shapes": [s.to_dict() for s in self.shapes],
            "connectors": [c.to_dict() for c in self.connectors],
            "cards": list(self.cards),
        }

    def summary_line(self) -> str:
        """Compact, unambiguous summary injected into `[Board: ...]` for Gemma 4."""
        if not self.shapes:
            return "empty"
        parts = []
        for s in self.shapes[-8:]:
            lbl = f" label='{s.label}'" if s.label else ""
            parts.append(f"#{s.id} {s.color_name} {s.shape} at {s.position}{lbl}")
        return ", ".join(parts)

    def _is_crowded(self, x: float, y: float, min_dist: float = 15.0) -> bool:
        return any(math.hypot(s.x - x, s.y - y) < min_dist for s in self.shapes)

    def _pick_coords(self, position: str, raw_x: Any, raw_y: Any) -> tuple[float, float, str]:
        if isinstance(raw_x, (int, float)) and isinstance(raw_y, (int, float)):
            x = max(12.0, min(88.0, float(raw_x)))
            y = max(16.0, min(84.0, float(raw_y)))
            return x, y, position or "center"

        pos = normalize_position(position)
        if pos and pos in POSITION_COORDS:
            bx, by = POSITION_COORDS[pos]
            if not self._is_crowded(bx, by):
                return bx, by, pos
            # Nudge horizontally/vertically around requested anchor so shapes never stack
            for dx, dy in ((14, 0), (-14, 0), (0, 14), (0, -14), (16, 12), (-16, 12)):
                nx = max(14.0, min(86.0, bx + dx))
                ny = max(18.0, min(82.0, by + dy))
                if not self._is_crowded(nx, ny):
                    return nx, ny, pos
            return bx, by, pos

        # No explicit position -> pick first clean non-overlapping slot
        for sx, sy in AUTO_SLOTS:
            if not self._is_crowded(sx, sy):
                return sx, sy, "center"
        idx = len(self.shapes) % len(AUTO_SLOTS)
        sx, sy = AUTO_SLOTS[idx]
        return sx, sy, "center"

    def resolve_shape(self, ref: Any, *, fallback_idx: int = -1) -> ShapeItem | None:
        """Resolves `#1`, `1`, `blue circle`, `roter kreis`, `blue`, `left`, `last`, `last2`, etc."""
        if not self.shapes:
            return None

        raw = str(ref if ref is not None else "").strip().lower()
        if not raw or raw in ("last", "letzte", "letzter", "letztes", "newest"):
            return self.shapes[-1]
        if raw in ("last2", "prev", "previous", "second_last", "vorletzte", "vorletzter"):
            return self.shapes[-2] if len(self.shapes) >= 2 else self.shapes[0]
        if raw in ("first", "erste", "erster", "erstes"):
            return self.shapes[0]

        # 1. Explicit numeric ID (`1`, `#1`, `id:2`, `#2 blue circle`)
        id_match = re.match(r"^(?:#|id[:\s]*)?(\d+)\b", raw)
        if id_match:
            target_id = int(id_match.group(1))
            for s in self.shapes:
                if s.id == target_id:
                    return s
            if 1 <= target_id <= len(self.shapes):
                return self.shapes[target_id - 1]

        # 2. Exact label match
        for s in reversed(self.shapes):
            if s.label and s.label.lower() == raw:
                return s

        # 3. Color + shape + position scoring (handles "blue circle", "roter kreis", "blauen", etc.)
        tokens = [t for t in re.split(r"[\s,_\-/#]+", raw) if t]
        want_color: str | None = None
        want_shape: str | None = None
        for tok in tokens:
            if want_color is None and tok in COLOR_ALIASES:
                want_color = COLOR_ALIASES[tok]
            if want_shape is None and tok in SHAPE_ALIASES:
                want_shape = SHAPE_ALIASES[tok]
        want_pos = normalize_position(raw)

        if want_color or want_shape or want_pos:
            best_item: ShapeItem | None = None
            best_score = 0
            for idx, s in enumerate(self.shapes):
                score = 0
                if want_color:
                    if s.color_name == want_color:
                        score += 10
                    else:
                        continue  # Never silently mismatch an explicitly requested color!
                if want_shape:
                    if s.shape == want_shape:
                        score += 6
                    else:
                        continue
                if want_pos:
                    if s.position == want_pos or want_pos in s.position:
                        score += 4
                if score > best_score or (score == best_score and score > 0):
                    best_score = score
                    best_item = s
            if best_item is not None:
                return best_item

        # 4. Spatial extreme fallback (`left`/`links`, `right`/`rechts`, `top`/`oben`, `bottom`/`unten`)
        if "left" in raw or "link" in raw:
            return min(self.shapes, key=lambda s: s.x)
        if "right" in raw or "recht" in raw:
            return max(self.shapes, key=lambda s: s.x)
        if "top" in raw or "oben" in raw:
            return min(self.shapes, key=lambda s: s.y)
        if "bottom" in raw or "unten" in raw:
            return max(self.shapes, key=lambda s: s.y)

        # 5. Positional fallback
        idx = max(0, min(len(self.shapes) - 1, fallback_idx if fallback_idx >= 0 else len(self.shapes) + fallback_idx))
        return self.shapes[idx]

    def apply_action(self, cmd: dict[str, Any]) -> None:
        action = str(cmd.get("action", "")).strip().lower()
        if action == "multi" and isinstance(cmd.get("steps"), list):
            for step in cmd["steps"]:
                if isinstance(step, dict):
                    self.apply_action(step)
            return

        if action == "clear":
            self.clear()
            return

        if action == "theme":
            _, hex_col = normalize_color(cmd.get("color"), default="gray")
            self.bg = hex_col
            if cmd.get("label"):
                self.cards.append({"action": "note", "text": str(cmd["label"])})
            return

        if action == "draw":
            shape = normalize_shape(cmd.get("shape"), default="circle")
            color_name, color_hex = normalize_color(cmd.get("color"), default="blue")
            count = max(1, min(6, int(cmd.get("count", 1) or 1)))
            size = max(44, min(130, int(cmd.get("size", 84) or 84)))
            raw_label = str(cmd.get("label", "") or "").strip()
            if raw_label.lower() in ("short label", "label", "none", "null"):
                raw_label = ""
            pos_str = str(cmd.get("position", "") or "")
            for i in range(count):
                x, y, norm_pos = self._pick_coords(
                    pos_str if i == 0 else "", cmd.get("x") if i == 0 else None, cmd.get("y") if i == 0 else None
                )
                sid = self.next_id
                self.next_id += 1
                self.shapes.append(
                    ShapeItem(
                        id=sid,
                        uid=f"s{sid}",
                        shape=shape,
                        color_name=color_name,
                        color=color_hex,
                        position=norm_pos,
                        x=x,
                        y=y,
                        size=size,
                        label=raw_label,
                    )
                )
            return

        if action == "connect":
            if len(self.shapes) < 2:
                return
            from_ref = cmd.get("from", "last2")
            to_ref = cmd.get("to", "last")
            a = self.resolve_shape(from_ref, fallback_idx=-2)
            b = self.resolve_shape(to_ref, fallback_idx=-1)
            # Guard against model emitting from:"last", to:"last"
            if a is not None and b is not None and a.uid == b.uid and len(self.shapes) >= 2:
                a = self.shapes[-2]
                b = self.shapes[-1]
            if a is not None and b is not None and a.uid != b.uid:
                # Avoid exact duplicate connector
                exists = any(
                    c.from_uid == a.uid and c.to_uid == b.uid for c in self.connectors
                )
                if not exists:
                    self.connectors.append(
                        ConnectorItem(
                            from_uid=a.uid,
                            to_uid=b.uid,
                            arrow=cmd.get("arrow", True) is not False,
                            label=str(cmd.get("label", "") or ""),
                        )
                    )
            return

        if action == "disconnect":
            raw_from = str(cmd.get("from", cmd.get("target", "")) or "").strip().lower()
            raw_to = str(cmd.get("to", "") or "").strip().lower()
            if raw_from in ("all", "alle") or raw_to in ("all", "alle"):
                self.connectors.clear()
                return
            if not self.connectors:
                return
            if not raw_from and not raw_to:
                self.connectors.pop()
                return
            a = self.resolve_shape(raw_from, fallback_idx=-2) if raw_from else None
            b = self.resolve_shape(raw_to, fallback_idx=-1) if raw_to else None
            if a is not None and b is not None and a.uid != b.uid:
                pair = {a.uid, b.uid}
                self.connectors = [c for c in self.connectors if {c.from_uid, c.to_uid} != pair]
            elif a is not None:
                self.connectors = [
                    c for c in self.connectors if c.from_uid != a.uid and c.to_uid != a.uid
                ]
            return

        if action == "modify":
            if not self.shapes:
                return
            raw_t = str(cmd.get("target", "last") or "last").strip().lower()
            if raw_t in ("all", "alle"):
                targets = list(self.shapes)
            else:
                one = self.resolve_shape(raw_t, fallback_idx=-1)
                targets = [one] if one is not None else []
            for s in targets:
                if cmd.get("color"):
                    s.color_name, s.color = normalize_color(cmd["color"], default=s.color_name)
                if cmd.get("shape"):
                    s.shape = normalize_shape(cmd["shape"], default=s.shape)
                if cmd.get("size"):
                    s.size = max(44, min(130, int(cmd["size"])))
                if cmd.get("position"):
                    pos = normalize_position(cmd["position"], default=s.position)
                    if pos in POSITION_COORDS:
                        s.position = pos
                        s.x, s.y = POSITION_COORDS[pos]
                if "label" in cmd and cmd["label"] is not None:
                    s.label = str(cmd["label"]).strip()
            return

        if action == "delete":
            if not self.shapes:
                return
            raw_t = str(cmd.get("target", "last") or "last").strip().lower()
            if raw_t in ("all", "alle"):
                self.clear()
                return
            victim = self.resolve_shape(raw_t, fallback_idx=-1)
            if victim is not None:
                self.shapes = [s for s in self.shapes if s.uid != victim.uid]
                self.connectors = [
                    c for c in self.connectors if c.from_uid != victim.uid and c.to_uid != victim.uid
                ]
            return

        if action == "timer":
            self.cards.append(
                {
                    "action": "timer",
                    "seconds": max(1, int(cmd.get("seconds", 60) or 60)),
                    "label": str(cmd.get("label", "Timer") or "Timer"),
                    "started_at_ms": int(time.time() * 1000),
                }
            )
            return

        if action in ("note", "reply"):
            text = str(cmd.get("text") or cmd.get("label") or "").strip()
            if text:
                self.cards.append({"action": action, "text": text})

    def apply_actions(self, actions: list[dict[str, Any]]) -> dict[str, Any]:
        for act in actions:
            if isinstance(act, dict):
                self.apply_action(act)
        return self.to_dict()

    def preview_actions(self, actions: list[dict[str, Any]]) -> dict[str, Any]:
        """Non-destructively previews speculative mid-sentence actions on a cloned board."""
        snap = self.clone()
        return snap.apply_actions(actions)

    def update_shape_coords(self, uid: str, x: float, y: float) -> None:
        """Persists user drag-and-drop moves from the frontend into canonical state."""
        for s in self.shapes:
            if s.uid == uid:
                s.x = max(6.0, min(94.0, float(x)))
                s.y = max(8.0, min(92.0, float(y)))
                break
