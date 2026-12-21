"""Persistent Gemma 4 MLX session with direct audio-token `inputs_embeds` streaming.

Core architectural invariants verified directly against `mlx_vlm.models.gemma4`:
1. Text embeddings MUST be scaled by `language_model.model.embed_scale`.
2. Gemma 4 Edge models (E2B / E4B) use Per-Layer Inputs (PLE): text tokens pass
   their real token IDs into `get_per_layer_inputs`, while audio/image soft tokens
   MUST pass `0` (matching `gemma4.py`).
3. Audio tokens enter directly via `inputs_embeds` with `mm_token_type_ids = 3`
   inside `<|audio> ... <audio|>` (`boa_token_id` / `eoa_token_id`), prefilling
   incrementally into the live `KVCache` + `RotatingKVCache` as each 480 ms chunk
   arrives.
4. `checkpoint()` / `rewind()` snapshot both `KVCache` offsets and
   `RotatingKVCache` sliding windows, enabling 0 ms `sys_mark` reuse and instant
   Barge-In rollback when the user interrupts mid-response.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Iterator

import mlx.core as mx

from model_compat import DEFAULT_MODEL

DEFAULT_SYSTEM = (
    "You are a fast, concise, real-time voice assistant running locally on macOS. "
    "You receive live audio directly as streaming audio tokens. "
    "Respond naturally and concisely in the same language the user speaks."
)


@dataclass
class GenerationStats:
    tokens: int = 0
    ttft_ms: float = 0.0
    decode_ms: float = 0.0
    aborted: bool = False


class AudioSession:
    """Open Gemma 4 MLX context with incremental audio-token prefill & cache checkpoints."""

    def __init__(
        self,
        model: Any,
        processor: Any,
        *,
        system_prompt: str = DEFAULT_SYSTEM,
        enable_thinking: bool = False,
    ):
        self.model = model
        self.lm = model.language_model
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.config = model.config
        self.enable_thinking = enable_thinking

        self.cache = self.lm.make_cache()
        self.length = 0
        self.queued_embeds: list[mx.array] = []
        self.queued_pli_ids: list[mx.array] = []
        self.queued_mm_types: list[mx.array] = []
        self.logits: mx.array | None = None

        self.audio_open = False
        self.turn_open = False
        self.audio_tokens_in_turn = 0
        self.total_audio_tokens = 0
        self.prefill_ms_in_turn = 0.0

        # Resolve Gemma 4 special token IDs dynamically from config / tokenizer
        self.boa_id = int(getattr(self.config, "boa_token_id", 256000))
        self.eoa_id = int(getattr(self.config, "eoa_token_id", 258883))
        self.audio_token_id = int(getattr(self.config, "audio_token_id", 258881))
        self.bos_id = self.tokenizer.bos_token_id

        self.stops: set[int] = set()
        eos = getattr(self.config, "eos_token_id", None)
        if isinstance(eos, int):
            self.stops.add(eos)
        elif isinstance(eos, (list, tuple)):
            self.stops.update(int(x) for x in eos)
        if self.tokenizer.eos_token_id is not None:
            self.stops.add(int(self.tokenizer.eos_token_id))
        for tok_str in ("<turn|>", "<end_of_turn>", "<eos>"):
            tid = self.tokenizer.convert_tokens_to_ids(tok_str)
            if isinstance(tid, int) and tid >= 0 and tid != self.tokenizer.unk_token_id:
                self.stops.add(tid)

        # Resolve actual floating-point embedding dtype (QuantizedEmbedding.weight is uint32!)
        self.embed_dtype = self.lm.model.embed_tokens(mx.array([0], dtype=mx.int32)).dtype

        # Detect exact Gemma 4 turn syntax from tokenizer
        self._use_gemma4_turns = self._has_token("<|turn>") and self._has_token("<turn|>")
        self._has_think_token = self._has_token("<|think|>")

        # Prefill BOS (`bos_mark`), lightweight transcription prefix (`_transcribe_mark`),
        # and task system prompt (`sys_mark`) once so all rewinds cost 0 ms.
        if self.bos_id is not None:
            self.tokens([int(self.bos_id)])
            self.flush()
        self.bos_mark = self.checkpoint()
        self._prefill_system(
            "Transcribe the spoken audio verbatim in the same language. "
            "Output ONLY the spoken words. If there is no speech, output nothing."
        )
        self._transcribe_mark = self.checkpoint()
        self.rewind(self.bos_mark)
        self._prefill_system(system_prompt)
        self.sys_mark = self.checkpoint()

    def _has_token(self, tok: str) -> bool:
        tid = self.tokenizer.convert_tokens_to_ids(tok)
        return isinstance(tid, int) and tid >= 0 and tid != self.tokenizer.unk_token_id

    def _encode_text(self, text: str) -> list[int]:
        return list(self.tokenizer.encode(text, add_special_tokens=False))

    def _prefill_system(self, system_prompt: str) -> None:
        think_prefix = "<|think|>\n" if (self.enable_thinking and self._has_think_token) else ""
        if system_prompt or think_prefix:
            if self._use_gemma4_turns:
                self.text(f"<|turn>system\n{think_prefix}{system_prompt}<turn|>\n")
            else:
                self.text(f"<start_of_turn>system\n{think_prefix}{system_prompt}<end_of_turn>\n")
        self.flush()

    def text(self, text: str) -> None:
        if text:
            self.tokens(self._encode_text(text))

    def tokens(self, ids: list[int]) -> None:
        """Queues text token IDs with Gemma 4 `embed_scale` and real PLE token IDs."""
        if not ids:
            return
        arr = mx.array(ids, dtype=mx.int32)
        embeds = self.lm.model.embed_tokens(arr) * self.lm.model.embed_scale
        self.queued_embeds.append(embeds)
        self.queued_pli_ids.append(arr)
        self.queued_mm_types.append(mx.zeros((len(ids),), dtype=mx.int32))

    def begin_audio_turn(self, prefix_text: str = "") -> None:
        """Opens a native Gemma 4 user audio turn: `<|turn>user\\n<|audio>`."""
        if self.audio_open:
            return
        if not self.turn_open:
            if self._use_gemma4_turns:
                self.text("<|turn>user\n")
            else:
                self.text("<start_of_turn>user\n")
            self.turn_open = True
        if prefix_text:
            self.text(prefix_text)
        self.tokens([self.boa_id])
        self.audio_open = True
        self.audio_tokens_in_turn = 0
        self.prefill_ms_in_turn = 0.0

    def audio_chunk(self, embeds: mx.array, *, flush_now: bool = True) -> float:
        """Streams `[N_tok, D_text]` audio embeddings directly into the open KV cache.

        Returns incremental prefill latency in milliseconds.
        """
        if embeds is None or embeds.shape[0] == 0:
            return 0.0
        if not self.audio_open:
            self.begin_audio_turn()

        n_tok = int(embeds.shape[0])
        self.queued_embeds.append(embeds)
        # Gemma 4 PLE invariant: multimodal soft tokens pass 0 into get_per_layer_inputs
        self.queued_pli_ids.append(mx.zeros((n_tok,), dtype=mx.int32))
        self.queued_mm_types.append(mx.full((n_tok,), 3, dtype=mx.int32))
        self.audio_tokens_in_turn += n_tok
        self.total_audio_tokens += n_tok

        if not flush_now:
            return 0.0
        dt_ms = self.flush()
        self.prefill_ms_in_turn += dt_ms
        return dt_ms

    def end_audio_turn(self, suffix_text: str = "") -> float:
        """Closes `<audio|>` + user turn and opens the model generation header."""
        if self.audio_open:
            self.tokens([self.eoa_id])
            self.audio_open = False
        if suffix_text:
            self.text(suffix_text)
        if self.turn_open:
            if self._use_gemma4_turns:
                header = "<turn|>\n<|turn>model\n"
            else:
                header = "<end_of_turn>\n<start_of_turn>model\n"
            self.text(header)
            self.turn_open = False
        dt_ms = self.flush()
        self.prefill_ms_in_turn += dt_ms
        return dt_ms

    def add_text_user_turn(self, user_text: str) -> float:
        """Sends a pure text user turn inside the same persistent audio session."""
        if self._use_gemma4_turns:
            header = f"<|turn>user\n{user_text}<turn|>\n<|turn>model\n"
        else:
            header = f"<start_of_turn>user\n{user_text}<end_of_turn>\n<start_of_turn>model\n"
        self.text(header)
        return self.flush()

    def flush(self) -> float:
        """Prefills all queued text/audio embeddings into the live KV cache in one GPU pass."""
        if not self.queued_embeds:
            return 0.0
        t0 = time.perf_counter()

        dtype = self.embed_dtype
        embeds = mx.concatenate(
            [e.astype(dtype) for e in self.queued_embeds], axis=0
        )[None]
        pli_ids = mx.concatenate(self.queued_pli_ids, axis=0)[None]
        mm_types = mx.concatenate(self.queued_mm_types, axis=0)[None]

        per_layer_inputs = None
        if self.lm.model.hidden_size_per_layer_input:
            per_layer_inputs = self.lm.model.get_per_layer_inputs(pli_ids)

        out = self.lm(
            inputs=None,
            inputs_embeds=embeds,
            cache=self.cache,
            per_layer_inputs=per_layer_inputs,
            mm_token_type_ids=mm_types,
            logits_to_keep=1,
        )
        self.logits = out.logits[0, -1]
        mx.eval(self.logits)

        self.length += int(embeds.shape[1])
        self.queued_embeds = []
        self.queued_pli_ids = []
        self.queued_mm_types = []
        return (time.perf_counter() - t0) * 1000.0

    def checkpoint(self) -> tuple:
        """Flushes queued tokens and snapshots both `KVCache` and `RotatingKVCache` layers."""
        self.flush()
        saved: list[tuple[str, Any]] = []
        to_eval: list[mx.array] = []

        for c in self.cache:
            if hasattr(c, "prefix_cache_snapshot"):
                snap = c.prefix_cache_snapshot()
                k, v = snap["state"]
                # Copy slices so future in-place writes in RotatingKVCache never mutate snapshot
                k_copy = mx.array(k) if k is not None else None
                v_copy = mx.array(v) if v is not None else None
                if k_copy is not None:
                    to_eval.append(k_copy)
                if v_copy is not None:
                    to_eval.append(v_copy)
                saved.append(
                    ("rotating", {"state": (k_copy, v_copy), "meta_state": snap["meta_state"]})
                )
            elif hasattr(c, "is_trimmable") and c.is_trimmable():
                saved.append(("kv", int(c.offset)))
            else:
                state = list(c.state) if hasattr(c, "state") else None
                saved.append(("generic", state))
                if state:
                    to_eval.extend(arr for arr in state if isinstance(arr, mx.array))

        if to_eval:
            mx.eval(*to_eval)

        return (
            self.length,
            self.audio_open,
            self.turn_open,
            self.audio_tokens_in_turn,
            self.total_audio_tokens,
            self.logits,
            saved,
        )

    def rewind(self, mark: tuple) -> None:
        """Restores KV + RotatingKVCache state cleanly (O(1) for KVCache, exact for sliding window)."""
        (
            self.length,
            self.audio_open,
            self.turn_open,
            self.audio_tokens_in_turn,
            self.total_audio_tokens,
            self.logits,
            saved,
        ) = mark

        for c, (kind, state) in zip(self.cache, saved):
            if kind == "kv":
                delta = int(c.offset) - int(state)
                if delta > 0:
                    c.trim(delta)
            elif kind == "rotating":
                k, v = state["state"]
                c.prefix_cache_restore(
                    {
                        "state": (
                            mx.array(k) if k is not None else None,
                            mx.array(v) if v is not None else None,
                        ),
                        "meta_state": state["meta_state"],
                    }
                )
            elif kind == "generic" and state is not None:
                c.state = state

        self.queued_embeds = []
        self.queued_pli_ids = []
        self.queued_mm_types = []

    def reset_to_system(self) -> None:
        """Rewinds cleanly back to the cached `sys_mark` prefix (0 ms system-prompt reuse)."""
        self.rewind(self.sys_mark)

    def _sample_next(self, logits: mx.array, temperature: float = 0.0) -> int:
        if temperature <= 0.0:
            return int(mx.argmax(logits).item())
        return int(mx.random.categorical(logits / temperature).item())

    def stream_answer(
        self,
        *,
        max_tokens: int = 256,
        temperature: float = 0.0,
        abort_check: Callable[[], bool] | None = None,
        close_turn: bool = True,
    ) -> Iterator[tuple[str, GenerationStats]]:
        """Streams decoded text chunks token-by-token with 1-token Barge-In abort latency."""
        self.flush()
        if self.logits is None:
            return

        stats = GenerationStats()
        t_start = time.perf_counter()
        generated: list[int] = []
        prev_text = ""

        tok = self._sample_next(self.logits, temperature=temperature)
        stats.ttft_ms = (time.perf_counter() - t_start) * 1000.0
        pending_tok: int | None = None

        try:
            while len(generated) < max_tokens:
                if abort_check is not None and abort_check():
                    stats.aborted = True
                    break
                if tok in self.stops:
                    break

                generated.append(tok)
                stats.tokens = len(generated)
                pending_tok = tok

                full_text = self.tokenizer.decode(generated, skip_special_tokens=False)
                delta = full_text[len(prev_text) :]
                prev_text = full_text
                if delta:
                    stats.decode_ms = (time.perf_counter() - t_start) * 1000.0
                    yield delta, stats

                # Step LM forward by 1 token (with exact PLE + embed_scale)
                tok_arr = mx.array([[tok]], dtype=mx.int32)
                embeds = self.lm.model.embed_tokens(tok_arr) * self.lm.model.embed_scale
                pli = (
                    self.lm.model.get_per_layer_inputs(tok_arr)
                    if self.lm.model.hidden_size_per_layer_input
                    else None
                )
                mm_types = mx.zeros((1, 1), dtype=mx.int32)

                out = self.lm(
                    inputs=None,
                    inputs_embeds=embeds,
                    cache=self.cache,
                    per_layer_inputs=pli,
                    mm_token_type_ids=mm_types,
                    logits_to_keep=1,
                )
                self.logits = out.logits[0, -1]
                mx.eval(self.logits)
                self.length += 1
                pending_tok = None
                tok = self._sample_next(self.logits, temperature=temperature)
        finally:
            # Critical: if caller `break`s out of the generator early (e.g. on closing `}`),
            # commit the yielded final token AND close `<turn|>\n` so the persistent KV cache
            # stays 100% valid across multi-turn voice conversations!
            if close_turn:
                if pending_tok is not None:
                    self.tokens([pending_tok])
                if self._use_gemma4_turns:
                    self.text("<turn|>\n")
                else:
                    self.text("<end_of_turn>\n")
                self.flush()

        stats.decode_ms = (time.perf_counter() - t_start) * 1000.0

    def answer(
        self,
        *,
        max_tokens: int = 256,
        temperature: float = 0.0,
        abort_check: Callable[[], bool] | None = None,
        close_turn: bool = True,
    ) -> tuple[str, GenerationStats]:
        parts: list[str] = []
        last_stats = GenerationStats()
        for piece, st in self.stream_answer(
            max_tokens=max_tokens,
            temperature=temperature,
            abort_check=abort_check,
            close_turn=close_turn,
        ):
            parts.append(piece)
            last_stats = st
        return "".join(parts).strip(), last_stats

    def probe_mid_sentence(
        self,
        *,
        max_tokens: int = 12,
        prefix_text: str = "",
        timeout_s: float | None = None,
        stop_fn: Callable[[str], bool] | None = None,
    ) -> str:
        """Speculatively peeks at Gemma 4's reaction *during* an open audio stream via rewind.

        Snapshots the exact live cache, closes `<audio|>` temporarily, optionally
        forces `prefix_text`, peeks up to `max_tokens` (stopping early on `stop_fn`
        or `timeout_s`), and rewinds cleanly so the audio stream continues untouched.
        """
        mark = self.checkpoint()
        t0 = time.perf_counter()
        try:
            self.end_audio_turn()
            parts: list[str] = []
            if prefix_text:
                self.text(prefix_text)
                parts.append(prefix_text)

            abort_cb = (
                (lambda: (time.perf_counter() - t0) > timeout_s)
                if timeout_s is not None
                else None
            )
            for piece, _ in self.stream_answer(
                max_tokens=max_tokens,
                close_turn=False,
                abort_check=abort_cb,
            ):
                parts.append(piece)
                if stop_fn is not None and stop_fn("".join(parts)):
                    break
            return "".join(parts).strip()
        finally:
            self.rewind(mark)


    def transcribe_embeds(
        self,
        embeds: mx.array,
        *,
        max_tokens: int = 80,
        abort_check: Callable[[], bool] | None = None,
    ) -> str:
        """Verbatim speech transcription from already-encoded audio embeddings."""
        if embeds is None or embeds.shape[0] == 0:
            return ""
        self.rewind(self._transcribe_mark)
        try:
            self.begin_audio_turn()
            self.audio_chunk(embeds, flush_now=False)
            self.end_audio_turn()
            txt, _ = self.answer(max_tokens=max_tokens, abort_check=abort_check, close_turn=False)
            if "<|channel>" in txt:
                txt = txt.split("<channel|>")[-1]
            return txt.strip()
        finally:
            self.reset_to_system()


def load_gemma4_audio(model_id: str = DEFAULT_MODEL):
    """Loads a validated Gemma 4 audio model + processor via `mlx_vlm`."""
    from mlx_vlm import load
    from model_compat import validate_loaded_model, validate_model_spec

    check = validate_model_spec(model_id)
    model, processor = load(model_id)
    validate_loaded_model(model, processor, model_id)
    return model, processor, check
