"""Unit tests for the modular whiteboard demo (normalizers, BoardState, parser, logger)."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "agent"))

from demo.board import (
    BoardState,
    extract_completed_actions,
    json_response_complete,
    parse_visual_commands,
)
from demo.prompts import normalize_color, normalize_position, normalize_shape
from demo.session_logger import SessionLogger


def test_normalizers() -> None:
    assert normalize_color("roter") == ("red", "#dc2626")
    assert normalize_color("blauen") == ("blue", "#2563eb")
    assert normalize_color("grün") == ("green", "#16a34a")
    assert normalize_color("#ff0000") == ("red", "#dc2626")
    assert normalize_color("#0000ff") == ("blue", "#2563eb")
    assert normalize_color(None)[0] == "blue"  # Never silently black

    assert normalize_shape("Kreis") == "circle"
    assert normalize_shape("Rechteck") == "square"
    assert normalize_shape("Dreieck") == "triangle"
    assert normalize_shape("Stern") == "star"

    assert normalize_position("oben rechts") == "top-right"
    assert normalize_position("top_right") == "top-right"
    assert normalize_position("top|left") == "top-left"
    assert normalize_position("unten links") == "bottom-left"
    assert normalize_position("Mitte") == "center"
    print("[PASS] test_normalizers")


def test_command_parser() -> None:
    arr = '[{"action":"draw","shape":"circle","color":"red"},{"action":"connect","from":"1","to":"2"}]'
    assert json_response_complete(arr)
    assert not json_response_complete('[{"action":"draw"')
    parsed = parse_visual_commands(arr)
    assert len(parsed) == 2
    assert parsed[0]["action"] == "draw"
    assert parsed[1]["action"] == "connect"

    # Multi-line NDJSON fallback
    ndjson = '{"action":"draw","shape":"circle","color":"red"}\n{"action":"draw","shape":"circle","color":"blue"}'
    parsed_nd = parse_visual_commands(ndjson)
    assert len(parsed_nd) == 2

    # Unwrap JSON nested inside reply.text
    wrapped = '{"action":"reply","text":"{\\"action\\":\\"draw\\",\\"shape\\":\\"star\\",\\"color\\":\\"yellow\\"}"}'
    parsed_w = parse_visual_commands(wrapped)
    assert parsed_w[0]["action"] == "draw" and parsed_w[0]["shape"] == "star"

    # Repair stray quote after boolean (`"arrow":true"`) from Turn 10 real log
    glitch = '[{"action":"draw","shape":"circle","color":"red"},{"action":"connect","from":"1","to":"2","arrow":true"}]'
    parsed_g = parse_visual_commands(glitch)
    assert len(parsed_g) == 2 and parsed_g[1]["action"] == "connect"

    # Incremental extraction from half-streamed JSON array
    partial = '[{"action":"draw","shape":"circle","color":"red"},{"action":"draw","shape":"cir'
    inc = extract_completed_actions(partial)
    assert len(inc) == 1 and inc[0]["color"] == "red"

    # Compact line-DSL parsing + incremental line extraction
    dsl = "D circle blue top-right\nD circle red bottom-left\nC 1 2\nU 1 2\nM 1 color=green\nT 120 Kaffee\nX 2"
    parsed_dsl = parse_visual_commands(dsl)
    assert len(parsed_dsl) == 7
    assert parsed_dsl[0] == {"action": "draw", "shape": "circle", "color": "blue", "position": "top-right"}
    assert parsed_dsl[2] == {"action": "connect", "from": "1", "to": "2", "arrow": True}
    assert parsed_dsl[3] == {"action": "disconnect", "from": "1", "to": "2"}
    assert parsed_dsl[4] == {"action": "modify", "target": "1", "color": "green"}
    assert parsed_dsl[5] == {"action": "timer", "seconds": 120, "label": "Kaffee"}
    assert parsed_dsl[6] == {"action": "delete", "target": "2"}

    inc_dsl = extract_completed_actions("D circle blue top-right\nD cir")
    assert len(inc_dsl) == 1 and inc_dsl[0]["position"] == "top-right"
    print("[PASS] test_command_parser")


def test_board_state_and_references() -> None:
    board = BoardState()
    # 1. Draw black (#1), blue (#2), red (#3)
    board.apply_actions(
        [
            {"action": "draw", "shape": "circle", "color": "black", "position": "left"},
            {"action": "draw", "shape": "circle", "color": "blue", "position": "top-right"},
            {"action": "draw", "shape": "circle", "color": "rot", "position": "center"},
        ]
    )
    assert len(board.shapes) == 3
    assert board.shapes[2].color_name == "red"
    assert board.shapes[2].color == "#dc2626"

    # 2. Connect specifically blue and red (by German color+shape phrase) -> MUST NOT pick black!
    board.apply_action({"action": "connect", "from": "blauen Kreis", "to": "roten Kreis", "arrow": True})
    assert len(board.connectors) == 1
    assert board.connectors[0].from_uid == "s2"
    assert board.connectors[0].to_uid == "s3"

    # 2b. Disconnect blue and red specifically, then reconnect
    board.apply_action({"action": "disconnect", "from": "blau", "to": "rot"})
    assert len(board.connectors) == 0
    board.apply_action({"action": "connect", "from": "2", "to": "3", "arrow": True})
    assert len(board.connectors) == 1

    # 3. Modify by `#2 blue circle` -> modifies s2, leaves s3 intact
    board.apply_action({"action": "modify", "target": "#2 blue circle", "color": "grün"})
    assert board.shapes[1].color_name == "green"
    assert board.shapes[2].color_name == "red"

    # 4. Non-destructive preview must not mutate committed board
    preview = board.preview_actions([{"action": "draw", "shape": "star", "color": "yellow", "position": "bottom-right"}])
    assert len(preview["shapes"]) == 4
    assert len(board.shapes) == 3

    # 5. Delete by `#1` -> removes s1, keeps s2 & s3 and their connector
    board.apply_action({"action": "delete", "target": "#1"})
    assert [s.id for s in board.shapes] == [2, 3]
    assert len(board.connectors) == 1

    # 6. Guard against from:"last", to:"last"
    board.connectors.clear()
    board.apply_action({"action": "connect", "from": "last", "to": "last"})
    assert len(board.connectors) == 1
    assert board.connectors[0].from_uid == "s2"
    assert board.connectors[0].to_uid == "s3"

    # 7. Auto-spacing prevents stacking two shapes at identical coords
    b2 = BoardState()
    b2.apply_actions(
        [
            {"action": "draw", "shape": "circle", "color": "red", "position": "center"},
            {"action": "draw", "shape": "circle", "color": "blue", "position": "center"},
        ]
    )
    assert (b2.shapes[0].x, b2.shapes[0].y) != (b2.shapes[1].x, b2.shapes[1].y)
    print("[PASS] test_board_state_and_references")


def test_session_logger() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        seen = []
        logger = SessionLogger(Path(tmp), "test-model", on_event=seen.append)
        tid = logger.next_turn_id()
        pcm = np.zeros(1600, dtype=np.float32)
        clip = logger.save_utterance_wav(tid, "ab", pcm)
        chunk = logger.save_chunk_wav(tid, 0, pcm)
        logger.log("ab_turn_done", {"turn_id": tid, "clip": clip, "chunks": [chunk], "transcript": "roter Kreis"})

        assert (logger.session_dir / clip).exists()
        assert (logger.session_dir / chunk).exists()
        lines = logger.events_path.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 2
        payload = json.loads(lines[-1])
        assert payload["kind"] == "ab_turn_done"
        assert payload["transcript"] == "roter Kreis"
        assert any(ev.get("type") == "debug_log" for ev in seen)
    print("[PASS] test_session_logger")


def main() -> None:
    test_normalizers()
    test_command_parser()
    test_board_state_and_references()
    test_session_logger()
    print("\nAll demo unit tests passed.")


if __name__ == "__main__":
    main()
