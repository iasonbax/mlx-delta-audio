"""Modular Voice Whiteboard Studio & A/B Audio Streaming Benchmark for Gemma 4 (MLX)."""

from .audio_io import record_utterance_from_mic, save_wav_16k_mono, trim_silence
from .board import BoardState, json_response_complete, parse_visual_commands
from .prompts import VISUAL_SYSTEM_PROMPT, normalize_color, normalize_position, normalize_shape

__all__ = [
    "BoardState",
    "VISUAL_SYSTEM_PROMPT",
    "json_response_complete",
    "normalize_color",
    "normalize_position",
    "normalize_shape",
    "parse_visual_commands",
    "record_utterance_from_mic",
    "save_wav_16k_mono",
    "trim_silence",
]
