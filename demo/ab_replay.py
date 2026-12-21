"""Deterministic WAV replay A/B race with mid-sentence speculative previews."""

from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

import numpy as np

from audio_tokens import (
    NATIVE_CHUNK_SAMPLES,
    SAMPLE_RATE,
    StreamingAudioEncoder,
    encode_audio_batch,
)

from .board import BoardState
from .inference import (
    MID_PROBE_MIN_TOKENS,
    MID_PROBE_STEP_TOKENS,
    decode_actions_streaming,
    probe_mid_sentence_actions,
    save_ab_artifacts,
    transcribe_audio_embeds,
)
from .session_logger import SessionLogger

if TYPE_CHECKING:
    from session import AudioSession


def run_ab_replay(
    *,
    model: Any,
    processor: Any,
    model_id: str,
    session: AudioSession,
    encoder: StreamingAudioEncoder,
    board_stream: BoardState,
    board_batch: BoardState,
    wav: np.ndarray,
    broadcast: Callable[[dict[str, Any]], None],
    logger: SessionLogger,
    out_path: Path,
    root_dir: Path,
    play_audio: bool = False,
    realtime_pacing: bool = True,
    pause_between_s: float = 1.2,
) -> dict[str, Any]:
    """Deterministic A/B replay on a saved WAV (with mid-sentence previews on Stream)."""
    sd = None
    if play_audio:
        import sounddevice as sd

    turn_id = logger.next_turn_id()
    dur_s = wav.size / SAMPLE_RATE
    expected_tokens = max(1, int(np.ceil(dur_s * 25.0)))
    step = int(SAMPLE_RATE * 0.08)

    board_stream.clear()
    board_batch.clear()
    clip_rel = logger.save_utterance_wav(turn_id, "replay", wav)
    logger.log("ab_replay_start", {"turn_id": turn_id, "duration_s": round(dur_s, 2), "clip": clip_rel})

    # ── RUN A: INCREMENTAL AUDIO-TOKEN STREAM ──
    broadcast(
        {
            "type": "run_start",
            "mode": "stream",
            "expected_tokens": expected_tokens,
            "board": board_stream.to_dict(),
        }
    )
    session.reset_to_system()
    encoder.reset()
    session.begin_audio_turn()

    if sd is not None:
        sd.play(wav, SAMPLE_RATE, blocking=False)

    t_play_s = time.perf_counter()
    bg_enc_ms = 0.0
    bg_pf_ms = 0.0
    streamed_during_speech = 0
    last_probe_tokens = 0
    first_preview_ts: float | None = None

    for idx in range(0, wav.size, step):
        frame = wav[idx : idx + step]
        if realtime_pacing:
            wait_s = t_play_s + (idx + frame.size) / SAMPLE_RATE - time.perf_counter()
            if wait_s > 0:
                time.sleep(wait_s)
        rms = float(np.sqrt(np.mean(frame * frame) + 1e-12))
        broadcast({"type": "audio_frame", "mode": "stream", "rms": round(rms, 4)})
        t_e = time.perf_counter()
        emb = encoder.push_pcm(frame)
        bg_enc_ms += (time.perf_counter() - t_e) * 1000.0
        if emb is not None:
            pf_ms = session.audio_chunk(emb, flush_now=True)
            bg_pf_ms += pf_ms
            streamed_during_speech += int(emb.shape[0])
            broadcast(
                {
                    "type": "kv_progress",
                    "mode": "stream",
                    "tokens": streamed_during_speech,
                    "prefill_ms": round(pf_ms, 1),
                    "kv_len": session.length,
                }
            )
            if (
                streamed_during_speech >= MID_PROBE_MIN_TOKENS
                and streamed_during_speech - last_probe_tokens >= MID_PROBE_STEP_TOKENS
                and (wav.size - (idx + step)) >= NATIVE_CHUNK_SAMPLES
            ):
                probed = probe_mid_sentence_actions(session)
                last_probe_tokens = streamed_during_speech
                if probed is not None:
                    raw_p, acts_p, p_ms = probed
                    if first_preview_ts is None:
                        first_preview_ts = time.perf_counter()
                    broadcast(
                        {
                            "type": "visual_preview",
                            "mode": "stream",
                            "tokens": streamed_during_speech,
                            "raw": raw_p,
                            "actions": acts_p,
                            "board": board_stream.preview_actions(acts_p),
                        }
                    )
                    logger.log(
                        "mid_probe",
                        {
                            "turn_id": turn_id,
                            "mode": "replay_stream",
                            "tokens": streamed_during_speech,
                            "probe_ms": round(p_ms, 1),
                            "raw_output": raw_p,
                            "parsed_actions": acts_p,
                        },
                    )

    t_end_s = time.perf_counter()
    broadcast({"type": "speech_end", "mode": "stream"})
    tail = encoder.flush()
    if tail is not None:
        session.audio_chunk(tail, flush_now=False)
    session.end_audio_turn()
    stream_tail_flush_ms = (time.perf_counter() - t_end_s) * 1000.0

    dec_s = decode_actions_streaming(
        session,
        board_stream,
        t_origin=t_end_s,
        on_token=lambda piece, ttft: broadcast(
            {"type": "token", "mode": "stream", "text": piece, "ttft_ms": ttft}
        ),
        on_step_board=lambda snap, count, ms: broadcast(
            {"type": "visual_step", "mode": "stream", "board": snap, "count": count, "ms": round(ms, 1)}
        ),
    )
    stream_ttft_ms = dec_s.ttft_ms
    stream_visual_ms = dec_s.total_ms
    stream_first_vis_ms = (
        (first_preview_ts - t_end_s) * 1000.0
        if first_preview_ts is not None
        else dec_s.first_action_ms
    )
    stream_raw = dec_s.raw
    stream_actions = dec_s.actions
    stream_snap = board_stream.apply_actions(stream_actions)

    broadcast(
        {
            "type": "visual_done",
            "mode": "stream",
            "turn_id": turn_id,
            "ttft_ms": round(stream_ttft_ms, 1),
            "first_visual_ms": round(stream_first_vis_ms, 1),
            "visual_ready_ms": round(stream_visual_ms, 1),
            "decode_tokens": dec_s.decode_tokens,
            "streamed_tokens": streamed_during_speech,
            "total_tokens": encoder.emitted_tokens,
            "encode_ms": round(bg_enc_ms, 1),
            "prefill_ms": round(bg_pf_ms, 1),
            "raw": stream_raw,
            "actions": stream_actions,
            "board": stream_snap,
        }
    )

    if sd is not None:
        sd.stop()
    time.sleep(pause_between_s)

    # ── RUN B: CLASSIC BATCH ──
    broadcast(
        {
            "type": "run_start",
            "mode": "batch",
            "expected_tokens": expected_tokens,
            "board": board_batch.to_dict(),
        }
    )
    session.reset_to_system()

    if sd is not None:
        sd.play(wav, SAMPLE_RATE, blocking=False)

    t_play_b = time.perf_counter()
    for idx in range(0, wav.size, step):
        frame = wav[idx : idx + step]
        if realtime_pacing:
            wait_s = t_play_b + (idx + frame.size) / SAMPLE_RATE - time.perf_counter()
            if wait_s > 0:
                time.sleep(wait_s)
        rms = float(np.sqrt(np.mean(frame * frame) + 1e-12))
        broadcast({"type": "audio_frame", "mode": "batch", "rms": round(rms, 4)})

    t_end_b = time.perf_counter()
    broadcast({"type": "speech_end", "mode": "batch"})

    embeds_b, n_tok_b = encode_audio_batch(model, processor, wav)
    batch_enc_ms = (time.perf_counter() - t_end_b) * 1000.0

    t_pf_b = time.perf_counter()
    session.begin_audio_turn()
    session.audio_chunk(embeds_b, flush_now=False)
    session.end_audio_turn()
    batch_pf_ms = (time.perf_counter() - t_pf_b) * 1000.0
    broadcast(
        {
            "type": "kv_progress",
            "mode": "batch",
            "tokens": n_tok_b,
            "prefill_ms": round(batch_pf_ms, 1),
            "kv_len": session.length,
        }
    )

    dec_b = decode_actions_streaming(
        session,
        board_batch,
        t_origin=t_end_b,
        on_token=lambda piece, ttft: broadcast(
            {"type": "token", "mode": "batch", "text": piece, "ttft_ms": ttft}
        ),
        on_step_board=lambda snap, count, ms: broadcast(
            {"type": "visual_step", "mode": "batch", "board": snap, "count": count, "ms": round(ms, 1)}
        ),
    )
    batch_ttft_ms = dec_b.ttft_ms
    batch_visual_ms = dec_b.total_ms
    batch_first_vis_ms = dec_b.first_action_ms
    batch_raw = dec_b.raw
    batch_actions = dec_b.actions
    batch_snap = board_batch.apply_actions(batch_actions)

    broadcast(
        {
            "type": "visual_done",
            "mode": "batch",
            "turn_id": turn_id,
            "ttft_ms": round(batch_ttft_ms, 1),
            "first_visual_ms": round(batch_first_vis_ms, 1),
            "visual_ready_ms": round(batch_visual_ms, 1),
            "decode_tokens": dec_b.decode_tokens,
            "streamed_tokens": 0,
            "total_tokens": n_tok_b,
            "encode_ms": round(batch_enc_ms, 1),
            "prefill_ms": round(batch_pf_ms, 1),
            "raw": batch_raw,
            "actions": batch_actions,
            "board": batch_snap,
        }
    )

    ttft_speedup = batch_ttft_ms / max(stream_ttft_ms, 1e-3)
    vis_speedup = batch_visual_ms / max(stream_visual_ms, 1e-3)
    broadcast(
        {
            "type": "summary",
            "stream_ttft_ms": stream_ttft_ms,
            "batch_ttft_ms": batch_ttft_ms,
            "stream_first_vis_ms": stream_first_vis_ms,
            "batch_first_vis_ms": batch_first_vis_ms,
            "stream_visual_ms": stream_visual_ms,
            "batch_visual_ms": batch_visual_ms,
            "ttft_speedup": ttft_speedup,
            "vis_speedup": vis_speedup,
        }
    )

    transcript, tr_ms = transcribe_audio_embeds(session, embeds_b)
    broadcast(
        {
            "type": "transcript",
            "mode": "ab",
            "turn_id": turn_id,
            "text": transcript,
            "clip": clip_rel,
        }
    )

    logger.log(
        "ab_replay_done",
        {
            "turn_id": turn_id,
            "duration_s": round(dur_s, 2),
            "clip": clip_rel,
            "transcript": transcript,
            "transcript_ms": round(tr_ms, 1),
            "stream_raw": stream_raw,
            "stream_ttft_ms": round(stream_ttft_ms, 1),
            "batch_raw": batch_raw,
            "batch_ttft_ms": round(batch_ttft_ms, 1),
            "ttft_speedup": round(ttft_speedup, 2),
        },
    )

    result = {
        "model": model_id,
        "duration_s": round(dur_s, 2),
        "audio_tokens": int(n_tok_b),
        "transcript": transcript,
        "stream": {
            "streamed_during_speech_tokens": streamed_during_speech,
            "bg_encode_ms": round(bg_enc_ms, 1),
            "bg_prefill_ms": round(bg_pf_ms, 1),
            "tail_flush_ms": round(stream_tail_flush_ms, 1),
            "ttft_after_speech_ms": round(stream_ttft_ms, 1),
            "visual_ready_ms": round(stream_visual_ms, 1),
            "raw": stream_raw,
            "actions": stream_actions,
        },
        "batch": {
            "encode_ms": round(batch_enc_ms, 1),
            "prefill_ms": round(batch_pf_ms, 1),
            "ttft_after_speech_ms": round(batch_ttft_ms, 1),
            "visual_ready_ms": round(batch_visual_ms, 1),
            "raw": batch_raw,
            "actions": batch_actions,
        },
        "ttft_speedup": round(ttft_speedup, 2),
        "visual_speedup": round(vis_speedup, 2),
    }
    save_ab_artifacts(result, out_path, root_dir)

    print("\n" + "-" * 68)
    print(f"A/B RESULT ({dur_s:.2f}s · {n_tok_b} tok · {model_id})")
    print(f"  Transcript: {transcript}")
    print(f"  Stream: TTFT {stream_ttft_ms:6.1f} ms | Visual {stream_visual_ms:6.1f} ms | {stream_raw}")
    print(f"  Batch : TTFT {batch_ttft_ms:6.1f} ms | Visual {batch_visual_ms:6.1f} ms | {batch_raw}")
    print(f"  Speedup: {ttft_speedup:.2f}x TTFT | {vis_speedup:.2f}x Visual")
    print("-" * 68)
    return result
