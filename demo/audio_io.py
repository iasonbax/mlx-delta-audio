"""WAV I/O, silence trimming, and macOS CoreAudio-safe native-rate microphone capture."""

from __future__ import annotations

import queue
import threading
import wave
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16_000


def resample_to_16k(pcm: np.ndarray, src_rate: int) -> np.ndarray:
    """Resamples mono float32 PCM from `src_rate` to 16 kHz cleanly without SciPy."""
    x = np.asarray(pcm, dtype=np.float32).reshape(-1)
    if x.size == 0 or src_rate == SAMPLE_RATE:
        return x
    # Exact integer decimation (e.g. 48 kHz -> 16 kHz: factor 3 box-filter anti-alias)
    if src_rate % SAMPLE_RATE == 0:
        factor = src_rate // SAMPLE_RATE
        n_out = x.size // factor
        if n_out == 0:
            return np.zeros(0, dtype=np.float32)
        return np.mean(x[: n_out * factor].reshape(n_out, factor), axis=1).astype(np.float32)
    n_out = max(1, int(round(x.size * SAMPLE_RATE / float(src_rate))))
    xp = np.linspace(0.0, 1.0, num=x.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
    return np.interp(x_new, xp, x).astype(np.float32)


def open_native_mic_stream(pcm_q: queue.Queue[np.ndarray], *, block_ms: int = 80):
    """Opens `sounddevice.InputStream` at the device's native sample rate (e.g. 48 kHz).

    Avoids macOS CoreAudio sample-rate conflicts with Screen Recording (`Cmd+Shift+5`)
    and QuickTime, which lock the microphone at 48 kHz and otherwise corrupt 16 kHz streams.
    Every callback frame is resampled cleanly to 16 kHz mono float32 before enqueueing.
    """
    import sounddevice as sd

    try:
        dev = sd.query_devices(kind="input")
        native_sr = int(round(float(dev.get("default_samplerate", 48_000))))
    except Exception:
        native_sr = 48_000
    if native_sr < SAMPLE_RATE:
        native_sr = SAMPLE_RATE
    blocksize = max(256, int(round(native_sr * block_ms / 1000.0)))

    def _cb(indata, frames, time_info, status):
        del frames, time_info, status
        mono_16k = resample_to_16k(indata[:, 0], native_sr)
        if mono_16k.size == 0:
            return
        try:
            pcm_q.put_nowait(mono_16k)
        except queue.Full:
            pass

    return sd.InputStream(
        samplerate=native_sr,
        channels=1,
        dtype="float32",
        blocksize=blocksize,
        callback=_cb,
    )


def save_wav_16k_mono(path: Path, pcm: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    int16 = (np.clip(pcm, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(int16.tobytes())


def trim_silence(wav: np.ndarray, margin_s: float = 0.12) -> np.ndarray:
    active = np.where(np.abs(wav) > 0.008)[0]
    if active.size == 0:
        return wav
    margin = int(margin_s * SAMPLE_RATE)
    return wav[max(0, int(active[0]) - margin) : min(wav.size, int(active[-1]) + margin)]


def record_utterance_from_mic(out_path: Path) -> np.ndarray:
    """Interactive terminal recorder using native CoreAudio sample rate -> 16 kHz mono."""
    print("\n" + "-" * 64)
    print("Sprachaufnahme (16 kHz Mono)")
    print('  z. B. "Male oben rechts einen blauen Kreis, dann einen roten Kreis und verbinde beide"')
    print('  oder  "Stell einen Timer auf 2 Minuten für Kaffee"')
    print("-" * 64)
    input("Enter zum Starten der Aufnahme … ")

    pcm_q: queue.Queue[np.ndarray] = queue.Queue(maxsize=2048)
    frames: list[np.ndarray] = []
    with open_native_mic_stream(pcm_q):
        input("Aufnahme läuft — sprich jetzt, dann Enter zum Stoppen … ")
    while not pcm_q.empty():
        frames.append(pcm_q.get_nowait())

    if not frames:
        raise RuntimeError("Keine Audio-Samples aufgenommen.")
    wav = trim_silence(np.concatenate(frames, axis=0).astype(np.float32))
    save_wav_16k_mono(out_path, wav)
    print(f"Gespeichert: {out_path} ({wav.size / SAMPLE_RATE:.2f} s)\n")
    return wav
