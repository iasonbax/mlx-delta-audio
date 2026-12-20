"""300 DPI Matplotlib benchmark figure generator for mlx-delta-audio.

Renders publication-grade latency breakdown charts from either:
  - `tests/results/visual_ab_latest.json` (single spoken command A/B race)
  - `tests/results/bench_durations.json`  (multi-duration 1.5s–10s scaling sweep)

Usage:
    env/bin/python tests/plot_results.py tests/results/visual_ab_latest.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def _style():
    plt.rcParams.update(
        {
            "figure.facecolor": "#0b0f17",
            "axes.facecolor": "#111827",
            "axes.edgecolor": "#334155",
            "axes.labelcolor": "#e2e8f0",
            "text.color": "#e2e8f0",
            "xtick.color": "#cbd5e1",
            "ytick.color": "#cbd5e1",
            "grid.color": "#1e293b",
            "font.sans-serif": ["SF Pro Display", "DejaVu Sans", "Arial"],
        }
    )


def plot_visual_ab(data: dict[str, Any], out_path: Path) -> None:
    """Stacked horizontal bar chart comparing Post-Speech Wait: Stream vs Batch."""
    _style()
    fig, ax = plt.subplots(figsize=(9.5, 4.2), dpi=300)

    s = data["stream"]
    b = data["batch"]

    labels = ["Classic Batch\n(Wait-for-Silence)", "Audio-Token Stream\n(Gemma 4 Live KV)"]
    y = np.arange(len(labels))
    h = 0.46

    enc_vals = [b["encode_ms"], 0.0]
    pf_vals = [b["prefill_ms"], s["tail_flush_ms"]]
    dec_vals = [
        max(0.0, b["visual_ready_ms"] - b["encode_ms"] - b["prefill_ms"]),
        max(0.0, s["visual_ready_ms"] - s["tail_flush_ms"]),
    ]

    ax.barh(y, enc_vals, height=h, color="#f59e0b", label="Audio Encode (USM + Conformer)")
    ax.barh(y, pf_vals, left=enc_vals, height=h, color="#3b82f6", label="LM Prefill / Tail Flush")
    left2 = [enc_vals[i] + pf_vals[i] for i in range(2)]
    ax.barh(y, dec_vals, left=left2, height=h, color="#10b981", label="JSON Visual Decode")

    totals = [b["visual_ready_ms"], s["visual_ready_ms"]]
    for yi, tot in zip(y, totals):
        ax.text(
            tot + max(totals) * 0.02,
            yi,
            f"{tot:.0f} ms",
            va="center",
            ha="left",
            fontsize=11,
            fontweight="bold",
            color="#f8fafc",
        )

    ax.set_yticks(y, labels, fontsize=11, fontweight="bold")
    ax.set_xlabel("Post-Speech Latency Until Visual Reaction (ms, lower is better)", fontsize=10)
    ax.set_xlim(0, max(totals) * 1.24)
    ax.grid(axis="x", linestyle="--", alpha=0.6)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.set_title(
        f"mlx-delta-audio: {data['duration_s']:.1f}s Spoken Command ({data['audio_tokens']} Audio Tokens) · "
        f"{data['ttft_speedup']:.1f}× Faster TTFT, {data['visual_speedup']:.1f}× Faster Visual",
        fontsize=11.5,
        fontweight="bold",
        pad=14,
    )
    ax.legend(loc="lower right", frameon=True, facecolor="#0b0f17", edgecolor="#334155", fontsize=9)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_duration_scaling(data: dict[str, Any], out_path: Path) -> None:
    """Line/bar scaling chart across 1.5s–10s utterance durations."""
    _style()
    rows = data["results"]
    durs = [f"{r['duration_s']:.1f}s\n({r['audio_tokens']} tok)" for r in rows]
    batch_ms = [r["batch_ttft_ms"] for r in rows]
    stream_ms = [r["stream_ttft_ms"] for r in rows]

    x = np.arange(len(rows))
    w = 0.36
    fig, ax = plt.subplots(figsize=(9.5, 4.6), dpi=300)

    ax.bar(x - w / 2, batch_ms, width=w, color="#f59e0b", label="Classic Batch TTFT (after speech)")
    ax.bar(x + w / 2, stream_ms, width=w, color="#10b981", label="Audio-Token Stream TTFT (after speech)")

    for i, (bm, sm, r) in enumerate(zip(batch_ms, stream_ms, rows)):
        ax.text(i - w / 2, bm + max(batch_ms) * 0.02, f"{bm:.0f}ms", ha="center", fontsize=8.5, color="#fbbf24")
        ax.text(
            i + w / 2,
            sm + max(batch_ms) * 0.02,
            f"{sm:.0f}ms\n({r['ttft_speedup']:.1f}×)",
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color="#34d399",
        )

    ax.set_xticks(x, durs, fontsize=9.5)
    ax.set_ylabel("Post-Speech Time-To-First-Token (ms)", fontsize=10)
    ax.set_ylim(0, max(batch_ms) * 1.22)
    ax.grid(axis="y", linestyle="--", alpha=0.6)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title(
        f"mlx-delta-audio Scaling ({data.get('model', 'Gemma 4')}): Constant Post-Speech TTFT vs. Linear Batch Growth",
        fontsize=11,
        fontweight="bold",
        pad=14,
    )
    ax.legend(loc="upper left", frameon=True, facecolor="#0b0f17", edgecolor="#334155", fontsize=9)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python tests/plot_results.py <result.json> [out.png]")
        sys.exit(1)
    src = Path(sys.argv[1])
    data = json.loads(src.read_text())
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else (ROOT / "assets/audio_benchmark_results.png")
    if "results" in data:
        plot_duration_scaling(data, out)
    else:
        plot_visual_ab(data, out)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
