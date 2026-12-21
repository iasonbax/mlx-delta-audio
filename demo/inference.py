"""Thin demo consumer wrappers around `AudioSession` (context, probing, streaming decode)."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from .board import (
    BoardState,
    extract_completed_actions,
    json_response_complete,
    parse_visual_commands,
)

if TYPE_CHECKING:
    from session import AudioSession

# Start mid-sentence probes once ~1.92 s of speech is in KV (avoids premature word-1 guesses)
MID_PROBE_MIN_TOKENS = 48
MID_PROBE_STEP_TOKENS = 36


@dataclass
class DecodeResult:
    raw: str
    actions: list[dict[str, Any]]
    ttft_ms: float
    first_action_ms: float
    total_ms: float
    decode_tokens: int


def prepare_turn_context(session: AudioSession, board: BoardState) -> str:
    """Rewinds to `sys_mark` and injects compact `[Board: ...]` + recent turn history."""
    session.reset_to_system()
    summary = board.summary_line()
    ctx_lines: list[str] = []
    if summary != "empty":
        ctx_lines.append(f"[Board: {summary}]")
    if board.recent_turns:
        ctx_lines.append(f"[Prev: {' | '.join(board.recent_turns[-2:])}]")
    if ctx_lines:
        session.text("<|turn>user\n" + "\n".join(ctx_lines) + "\n")
        session.turn_open = True
        session.flush()
    return summary


def decode_actions_streaming(
    session: AudioSession,
    board: BoardState,
    *,
    t_origin: float,
    base_offset_ms: float = 0.0,
    max_tokens: int = 96,
    abort_check: Callable[[], bool] | None = None,
    on_token: Callable[[str, float], None] | None = None,
    on_step_board: Callable[[dict[str, Any], int, float], None] | None = None,
) -> DecodeResult:
    """Decodes compact DSL lines (or JSON fallback) and streams each finished action live."""
    parts: list[str] = []
    ttft_ms: float | None = None
    first_action_ms: float | None = None
    emitted_count = 0
    decode_tokens = 0

    for piece, st in session.stream_answer(max_tokens=max_tokens, abort_check=abort_check):
        now_ms = base_offset_ms + (time.perf_counter() - t_origin) * 1000.0
        decode_tokens = st.tokens
        if ttft_ms is None:
            ttft_ms = now_ms
        parts.append(piece)
        if on_token is not None:
            on_token(piece, ttft_ms)

        joined = "".join(parts)
        if ("\n" in piece or "}" in piece) and on_step_board is not None:
            completed = extract_completed_actions(joined)
            if len(completed) > emitted_count:
                emitted_count = len(completed)
                if first_action_ms is None:
                    first_action_ms = now_ms
                on_step_board(board.preview_actions(completed), emitted_count, now_ms)

        if joined.lstrip().startswith(("{", "[")) and json_response_complete(joined):
            break

    total_ms = base_offset_ms + (time.perf_counter() - t_origin) * 1000.0
    raw = "".join(parts).strip()
    actions = parse_visual_commands(raw)
    return DecodeResult(
        raw=raw,
        actions=actions,
        ttft_ms=ttft_ms if ttft_ms is not None else total_ms,
        first_action_ms=first_action_ms if first_action_ms is not None else total_ms,
        total_ms=total_ms,
        decode_tokens=decode_tokens,
    )


def probe_mid_sentence_actions(
    session: AudioSession,
    *,
    max_tokens: int = 48,
    timeout_s: float = 0.65,
) -> tuple[str, list[dict[str, Any]], float] | None:
    """Fast (~100-180 ms) speculative DSL peek during active speech via `AudioSession`."""
    t0 = time.perf_counter()
    raw = session.probe_mid_sentence(
        max_tokens=max_tokens,
        timeout_s=timeout_s,
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    if not raw:
        return None
    actions = parse_visual_commands(raw)
    if not actions or all(a.get("action") == "reply" for a in actions):
        return None
    return raw, actions, dt_ms


def transcribe_audio_embeds(
    session: AudioSession,
    embeds: Any,
    *,
    abort_check: Callable[[], bool] | None = None,
) -> tuple[str, float]:
    """Post-turn verbatim transcription via `AudioSession.transcribe_embeds`."""
    if embeds is None or embeds.shape[0] == 0:
        return "", 0.0
    t0 = time.perf_counter()
    txt = session.transcribe_embeds(embeds, max_tokens=96, abort_check=abort_check)
    return txt, (time.perf_counter() - t0) * 1000.0


def save_ab_artifacts(
    result: dict[str, Any], out_path: Path, root_dir: Path
) -> None:
    """Writes A/B benchmark JSON and updates the 300 DPI matplotlib figure."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    try:
        from tests.plot_results import plot_visual_ab

        plot_visual_ab(result, root_dir / "assets/audio_benchmark_results.png")
    except Exception:
        pass
