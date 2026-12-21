"""CLI entrypoint for the Minimalist Gemma 4 Live Voice Studio & A/B Audio Benchmark.

Implementation is cleanly modularized inside `demo/`:
  - `demo/prompts.py`        : German/English system prompt & canonical normalizers
  - `demo/board.py`          : Single-source-of-truth BoardState & reference resolver
  - `demo/session_logger.py` : Structured JSONL + WAV snippet debug logger
  - `demo/ab_runner.py`      : Live & Replay A/B runners + mid-sentence probing
  - `demo/controller.py`     : Single-GPU-thread AudioStudioController
  - `demo/server.py`         : Stdlib HTTP + SSE server
  - `demo/static/`           : Split HTML, CSS, and JS studio UI

Usage:
    env/bin/python tests/visual_audio_demo.py --model mlx-community/gemma-4-e2b-it-4bit
    env/bin/python tests/visual_audio_demo.py --record --play
    env/bin/python tests/visual_audio_demo.py --file logs/demo_voice.wav --play
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "agent"))

from demo.audio_io import record_utterance_from_mic
from demo.controller import AudioStudioController
from demo.server import start_server
from live_agent import read_wav_16k_mono
from model_compat import DEFAULT_MODEL


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Minimalist Gemma 4 Live Voice Studio & A/B Benchmark"
    )
    parser.add_argument(
        "--model",
        default="mlx-community/gemma-4-e4b-it-4bit",
        help="Gemma 4 audio model (default: e4b-it-4bit for best German accuracy; use e2b-it-4bit for 16GB Macs)",
    )
    parser.add_argument("--live", action="store_true", help="Start immediately in live microphone mode")
    parser.add_argument("--record", action="store_true", help="Record voice from terminal & run A/B race")
    parser.add_argument("--file", default=None, help="WAV file to replay in A/B mode")
    parser.add_argument("--play", action="store_true", help="Play audio through speakers during A/B race")
    parser.add_argument("--fast", action="store_true", help="Skip 1x real-time pacing in A/B mode")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-open", action="store_true")
    parser.add_argument("--out", default=str(ROOT / "tests/results/visual_ab_latest.json"))
    args = parser.parse_args()

    print(f"Lade {args.model} …")
    wav_path = Path(args.file) if args.file else (ROOT / "logs/demo_voice.wav")
    ctrl = AudioStudioController(args.model, wav_path, Path(args.out), ROOT)
    ctrl.wait_until_ready()
    url = start_server(ctrl, port=args.port)
    print(f"Studio läuft unter: {url}")
    print(f"Debug-Logs:         {ctrl.logger.events_path}")

    default_tab = "ab" if (args.record or args.file) else "live"
    ctrl.broadcast(
        {
            "type": "init",
            "model": args.model,
            "status": "Bereit",
            "default_tab": default_tab,
            "session_dir": str(ctrl.logger.session_dir),
        }
    )

    if not args.no_open:
        import webbrowser

        webbrowser.open(url)

    if args.record:
        wav = record_utterance_from_mic(wav_path)
        ctrl.run_ab_race(wav, play_audio=args.play, realtime_pacing=not args.fast)
    elif args.file:
        wav = read_wav_16k_mono(args.file)
        ctrl.run_ab_race(wav, play_audio=args.play, realtime_pacing=not args.fast)
    elif args.live:
        ctrl.start_live()

    print("Ctrl+C zum Beenden.")
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        ctrl.stop_live()
        ctrl.stop_ab_live()
        print("\nBeendet.")


if __name__ == "__main__":
    main()
