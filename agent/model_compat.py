"""Model compatibility & Apple Silicon memory guard for Audio Harness.

Validates a Hugging Face repo ID or local directory *before* downloading multi-GB
weights, ensuring the checkpoint is a native-audio Gemma 4 MLX model (`audio_config`
present) and fits comfortably in Unified Memory.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download, scan_cache_dir

SUPPORTED_MODEL_TYPES: frozenset[str] = frozenset(
    {
        "gemma4",
        "gemma4_unified",
    }
)

DEFAULT_MODEL = "mlx-community/gemma-4-e2b-it-4bit"

RECOMMENDED_MODELS: tuple[dict[str, Any], ...] = (
    {
        "id": "mlx-community/gemma-4-e2b-it-4bit",
        "label": "Gemma 4 E2B (4-bit)",
        "est_gb": 2.9,
        "notes": "Fastest local 25 Hz audio stream (~2.9 GB)",
    },
    {
        "id": "mlx-community/gemma-4-e4b-it-4bit",
        "label": "Gemma 4 E4B (4-bit)",
        "est_gb": 4.6,
        "notes": "Stronger German/English audio reasoning (~4.6 GB)",
    },
    {
        "id": "mlx-community/gemma-4-e4b-it-OptiQ-4bit",
        "label": "Gemma 4 E4B (OptiQ 4-bit)",
        "est_gb": 4.8,
        "notes": "PLE-safe mixed-precision quantization (~4.8 GB)",
    },
    {
        "id": "mlx-community/gemma-4-e4b-it-8bit",
        "label": "Gemma 4 E4B (8-bit)",
        "est_gb": 8.2,
        "notes": "Highest acoustic fidelity on 24 GB+ Macs (~8.2 GB)",
    },
)


class IncompatibleModelError(ValueError):
    """Raised when a model lacks prerequisites for Gemma 4 causal audio streaming."""


@dataclass(frozen=True)
class ModelCheck:
    repo_id: str
    model_type: str
    audio_ms_per_token: int
    chunk_tokens: int
    context_left: int
    context_right: int
    estimated_gb: float | None
    ram_gb: float
    warnings: tuple[str, ...] = ()


def system_ram_gb() -> float:
    try:
        total_bytes = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        return round(total_bytes / (1024**3), 1)
    except (AttributeError, ValueError, OSError):
        return 16.0


def list_cached_models() -> dict[str, float]:
    """Returns `{repo_id: size_gb}` for locally cached Hugging Face repos."""
    cached: dict[str, float] = {}
    try:
        cache_info = scan_cache_dir()
        for repo in cache_info.repos:
            cached[repo.repo_id] = round(repo.size_on_disk / 1e9, 2)
    except Exception:
        pass
    return cached


def _load_config_dict(repo_or_path: str) -> tuple[dict[str, Any], float | None]:
    """Loads only `config.json` (~4 KB) plus cached/index weight size if known."""
    p = Path(repo_or_path).expanduser()
    if p.is_dir():
        cfg_file = p / "config.json"
        if not cfg_file.exists():
            raise IncompatibleModelError(f"Kein config.json im lokalen Ordner '{p}'.")
        size_bytes = sum(f.stat().st_size for f in p.glob("*.safetensors"))
        est_gb = round(size_bytes / 1e9, 1) if size_bytes > 0 else None
        return json.loads(cfg_file.read_text()), est_gb

    cached_gb = list_cached_models().get(repo_or_path)

    try:
        cfg_path = hf_hub_download(repo_or_path, "config.json")
    except Exception as exc:
        raise IncompatibleModelError(
            f"Konnte config.json für '{repo_or_path}' nicht laden ({exc}). "
            "Prüfe Repo-ID oder Internetverbindung."
        ) from exc

    cfg = json.loads(Path(cfg_path).read_text())

    if cached_gb is None:
        try:
            idx_path = hf_hub_download(repo_or_path, "model.safetensors.index.json")
            idx = json.loads(Path(idx_path).read_text())
            total_size = idx.get("metadata", {}).get("total_size")
            if isinstance(total_size, (int, float)) and total_size > 0:
                cached_gb = round(float(total_size) / 1e9, 1)
        except Exception:
            pass

    return cfg, cached_gb


def validate_config_dict(
    cfg: dict[str, Any],
    repo_id: str,
    *,
    estimated_gb: float | None = None,
    ram_gb: float | None = None,
) -> ModelCheck:
    """Validates a model's `config.json` against Gemma 4 audio streaming prerequisites."""
    ram = system_ram_gb() if ram_gb is None else ram_gb
    model_type = str(cfg.get("model_type", "")).lower()

    if model_type not in SUPPORTED_MODEL_TYPES:
        supported = ", ".join(sorted(SUPPORTED_MODEL_TYPES))
        raise IncompatibleModelError(
            f"Architektur '{model_type or 'unbekannt'}' ('{repo_id}') wird vom Gemma-4-Audio-Harness "
            f"nicht unterstützt. Unterstützte Architekturen: {supported}."
        )

    audio_cfg = cfg.get("audio_config")
    if not isinstance(audio_cfg, dict) or not audio_cfg:
        raise IncompatibleModelError(
            f"'{repo_id}' hat kein `audio_config` (z. B. Gemma 4 26B/31B ohne Audio-Tower). "
            "Für direktes Audio-Token-Streaming wird eine Gemma-4-Variante mit nativem Audio-Encoder "
            "benötigt (z. B. `mlx-community/gemma-4-e2b-it-4bit` oder `mlx-community/gemma-4-e4b-it-4bit`)."
        )

    ms_per_token = int(cfg.get("audio_ms_per_token", 40))
    chunk_tokens = int(audio_cfg.get("attention_chunk_size", 12))
    context_left = int(audio_cfg.get("attention_context_left", 13))
    context_right = int(audio_cfg.get("attention_context_right", 0))

    warnings: list[str] = []
    if context_right > 0:
        warnings.append(
            f"Audio-Encoder hat attention_context_right={context_right} (Lookahead nötig)."
        )

    max_safe_gb = round(ram * 0.78, 1)
    if estimated_gb is not None:
        if estimated_gb > max_safe_gb:
            raise IncompatibleModelError(
                f"'{repo_id}' benötigt ca. {estimated_gb:.1f} GB Gewichte — das überschreitet die "
                f"sichere Grenze von ~{max_safe_gb:.1f} GB auf diesem {ram:.0f}-GB-Mac. "
                "Bitte eine 4-bit- oder kleinere Variante (E2B/E4B) wählen."
            )
        if estimated_gb > ram * 0.60:
            warnings.append(
                f"Großes Modell (~{estimated_gb:.1f} GB auf {ram:.0f} GB RAM): "
                "Laden und Prefill können spürbar langsamer sein."
            )

    if "quantization" not in cfg and "quantization_config" not in cfg:
        warnings.append(
            "Keine MLX-Quantisierung in config.json erkannt (evtl. BF16-Gewichte). "
            "Für Apple Silicon werden 4-bit/8-bit-MLX-Checkpoints empfohlen."
        )

    return ModelCheck(
        repo_id=repo_id,
        model_type=model_type,
        audio_ms_per_token=ms_per_token,
        chunk_tokens=chunk_tokens,
        context_left=context_left,
        context_right=context_right,
        estimated_gb=estimated_gb,
        ram_gb=ram,
        warnings=tuple(warnings),
    )


def validate_model_spec(repo_or_path: str) -> ModelCheck:
    """Pre-flight validation before downloading or loading weights."""
    cfg, est_gb = _load_config_dict(repo_or_path)
    return validate_config_dict(cfg, repo_or_path, estimated_gb=est_gb)


def validate_loaded_model(model: Any, processor: Any, repo_id: str) -> None:
    """Post-load interface check guaranteeing StreamingAudioEncoder & AudioSession work."""
    if getattr(model, "audio_tower", None) is None or getattr(model, "embed_audio", None) is None:
        raise IncompatibleModelError(
            f"'{repo_id}' hat keinen geladenen `audio_tower` / `embed_audio`."
        )
    if getattr(model, "language_model", None) is None or not hasattr(model.language_model, "make_cache"):
        raise IncompatibleModelError(
            f"'{repo_id}' hat kein kompatibles `language_model.make_cache()`."
        )
    if getattr(processor, "feature_extractor", None) is None:
        raise IncompatibleModelError(
            f"'{repo_id}' liefert keinen `feature_extractor` für USM-Mel-Spektrogramme."
        )
