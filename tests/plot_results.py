"""300 DPI Light-Mode Matplotlib benchmark figure generator for mlx-delta-audio.

Clean editorial white-paper aesthetic supporting:
  1. Single-utterance A/B race (`plot_visual_ab`: 2-panel TTFT + Total Reaction)
  2. Multi-duration scaling sweep (`plot_duration_scaling` / `plot_e2b_vs_e4b_scaling`)

Usage:
    env/bin/python tests/plot_results.py tests/results/visual_ab_latest.json
    env/bin/python tests/plot_results.py tests/results/bench_e2b_vs_e4b.json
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


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#ffffff",
            "axes.edgecolor": "#d1d5db",
            "axes.labelcolor": "#111827",
            "text.color": "#111827",
            "xtick.color": "#4b5563",
            "ytick.color": "#111827",
            "grid.color": "#e5e7eb",
            "font.sans-serif": ["SF Pro Text", "Helvetica Neue", "DejaVu Sans", "Arial"],
        }
    )


def plot_visual_ab(data: dict[str, Any], out_path: Path) -> None:
    """Two-panel chart: Top = Post-Speech TTFT (the Delta win), Bottom = Full Visual Reaction."""
    _style()
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(9.2, 5.4), dpi=300, gridspec_kw={"height_ratios": [1, 1.15]}
    )

    s = data["stream"]
    b = data["batch"]
    labels = ["Classic Batch\n(Wait-for-Silence)", "Audio-Token Stream\n(Gemma 4 Live KV)"]
    y = np.arange(len(labels))
    h = 0.48

    # Panel 1: Post-Speech TTFT (Audio Encode + KV Prefill)
    ttft_vals = [b["ttft_after_speech_ms"], s["ttft_after_speech_ms"]]
    ax1.barh(y, ttft_vals, height=h, color=["#9ca3af", "#111827"], edgecolor="#ffffff")
    for yi, val in zip(y, ttft_vals):
        ax1.text(
            val + max(ttft_vals) * 0.025,
            yi,
            f"{val:.1f} ms",
            va="center",
            ha="left",
            fontsize=10.5,
            fontweight="bold",
            color="#111827",
        )
    ax1.set_yticks(y, labels, fontsize=10, fontweight="semibold")
    ax1.set_xlim(0, max(ttft_vals) * 1.28)
    ax1.set_xlabel("Post-Speech Time-To-First-Token (ms, lower is better)", fontsize=9)
    ax1.set_title(
        f"1. Post-Speech TTFT ({data['duration_s']:.1f}s Audio · {data['audio_tokens']} tok) — "
        f"{data['ttft_speedup']:.1f}× Faster with Delta Audio Streaming",
        fontsize=10.5,
        fontweight="bold",
        loc="left",
        pad=8,
    )
    ax1.grid(axis="x", linestyle="-", linewidth=0.7)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel 2: Full Post-Speech Breakdown (Encode + Prefill + Compact DSL Decode)
    enc_vals = [b["encode_ms"], 0.0]
    pf_vals = [b["prefill_ms"], s["tail_flush_ms"]]
    dec_vals = [
        max(0.0, b["visual_ready_ms"] - b["encode_ms"] - b["prefill_ms"]),
        max(0.0, s["visual_ready_ms"] - s["tail_flush_ms"]),
    ]
    ax2.barh(y, enc_vals, height=h, color="#d1d5db", edgecolor="#ffffff", label="Audio Encode")
    ax2.barh(y, pf_vals, left=enc_vals, height=h, color="#6b7280", edgecolor="#ffffff", label="LM Prefill / Tail")
    left2 = [enc_vals[i] + pf_vals[i] for i in range(2)]
    ax2.barh(y, dec_vals, left=left2, height=h, color="#111827", edgecolor="#ffffff", label="Command Decode")

    totals = [b["visual_ready_ms"], s["visual_ready_ms"]]
    for yi, tot in zip(y, totals):
        ax2.text(
            tot + max(totals) * 0.02,
            yi,
            f"{tot:.0f} ms",
            va="center",
            ha="left",
            fontsize=10.5,
            fontweight="bold",
            color="#111827",
        )
    ax2.set_yticks(y, labels, fontsize=10, fontweight="semibold")
    ax2.set_xlim(0, max(totals) * 1.24)
    ax2.set_xlabel("Total Post-Speech Latency Until All Actions Complete (ms)", fontsize=9)
    ax2.set_title(
        f"2. End-to-End Post-Speech Reaction ({data.get('model', 'Gemma 4')}) — {data['visual_speedup']:.2f}× Faster",
        fontsize=10.5,
        fontweight="bold",
        loc="left",
        pad=10,
    )
    ax2.legend(loc="upper right", frameon=True, facecolor="#ffffff", edgecolor="#e5e7eb", fontsize=8.2)
    ax2.grid(axis="x", linestyle="-", linewidth=0.7)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(h_pad=2.0)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_duration_scaling(data: dict[str, Any], out_path: Path) -> None:
    """Clean white scaling chart across utterance durations."""
    _style()
    rows = data["results"]
    durs = [f"{r['duration_s']:.1f}s\n({r['audio_tokens']} tok)" for r in rows]
    batch_ms = [r["batch_ttft_ms"] for r in rows]
    stream_ms = [r["stream_ttft_ms"] for r in rows]

    x = np.arange(len(rows))
    w = 0.34
    fig, ax = plt.subplots(figsize=(9.2, 4.4), dpi=300)

    ax.bar(x - w / 2, batch_ms, width=w, color="#d1d5db", label="Classic Batch TTFT (after speech)")
    ax.bar(x + w / 2, stream_ms, width=w, color="#111827", label="Audio-Token Stream TTFT (after speech)")

    for i, (bm, sm, r) in enumerate(zip(batch_ms, stream_ms, rows)):
        ax.text(i - w / 2, bm + max(batch_ms) * 0.02, f"{bm:.0f} ms", ha="center", fontsize=8.5, color="#6b7280")
        ax.text(
            i + w / 2,
            sm + max(batch_ms) * 0.02,
            f"{sm:.0f} ms\n({r['ttft_speedup']:.1f}×)",
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color="#111827",
        )

    ax.set_xticks(x, durs, fontsize=9.5)
    ax.set_ylabel("Post-Speech Time-To-First-Token (ms)", fontsize=9.5)
    ax.set_ylim(0, max(batch_ms) * 1.24)
    ax.grid(axis="y", linestyle="-", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title(
        f"mlx-delta-audio Scaling ({data.get('model', 'Gemma 4')}): O(1) Post-Speech TTFT vs. Linear Batch Growth",
        fontsize=11,
        fontweight="bold",
        pad=14,
    )
    ax.legend(loc="upper left", frameon=True, facecolor="#ffffff", edgecolor="#e5e7eb", fontsize=8.5)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_e2b_vs_e4b_scaling(report: dict[str, Any], out_path: Path) -> None:
    """Side-by-side scaling chart comparing Gemma 4 E2B & E4B (flat stream vs growing batch TTFT)."""
    _style()
    models = list(report["models"].items())
    fig, axes = plt.subplots(1, len(models), figsize=(10.8, 4.3), dpi=300, sharey=True)
    if len(models) == 1:
        axes = [axes]

    global_max = max(
        r["batch_ttft_ms"] for _, mdata in models for r in mdata["scaling"]
    )

    for ax, (model_id, mdata) in zip(axes, models):
        rows = mdata["scaling"]
        durs = [f"{r['duration_s']:.1f}s" for r in rows]
        batch_ms = [r["batch_ttft_ms"] for r in rows]
        stream_ms = [r["stream_ttft_ms"] for r in rows]
        x = np.arange(len(rows))
        w = 0.35

        ax.bar(x - w / 2, batch_ms, width=w, color="#d1d5db", label="Classic Batch TTFT")
        ax.bar(x + w / 2, stream_ms, width=w, color="#111827", label="Delta Stream TTFT")

        for i, (bm, sm, r) in enumerate(zip(batch_ms, stream_ms, rows)):
            ax.text(i - w / 2, bm + global_max * 0.02, f"{bm:.0f}", ha="center", fontsize=8, color="#6b7280")
            ax.text(
                i + w / 2,
                sm + global_max * 0.02,
                f"{sm:.0f}ms\n({r['ttft_speedup']:.0f}×)",
                ha="center",
                fontsize=7.8,
                fontweight="bold",
                color="#111827",
            )

        short_name = model_id.split("/")[-1]
        ax.set_title(short_name, fontsize=10.5, fontweight="bold", pad=10)
        ax.set_xticks(x, durs, fontsize=9)
        ax.set_xlabel("Speech length (real recordings, 25 audio tokens per second)", fontsize=8.8)
        ax.set_ylim(0, global_max * 1.24)
        ax.grid(axis="y", linestyle="-", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("TTFT after end-of-speech detection (ms)", fontsize=9.5)
    axes[0].legend(loc="upper left", frameon=True, facecolor="#ffffff", edgecolor="#e5e7eb", fontsize=8.2)
    fig.suptitle(
        "mlx-delta-audio: Stream TTFT Stays Flat While Batch Grows With Speech Length (Apple M4 Pro, MLX)",
        fontsize=11.5,
        fontweight="bold",
        y=0.98,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, dpi=300)
    plt.close(fig)




def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python tests/plot_results.py <result.json> [out.png]")
        sys.exit(1)
    src = Path(sys.argv[1])
    data = json.loads(src.read_text())
    if "models" in data:
        out = Path(sys.argv[2]) if len(sys.argv) > 2 else (ROOT / "assets/audio_scaling.png")
        plot_e2b_vs_e4b_scaling(data, out)
    elif "results" in data:
        out = Path(sys.argv[2]) if len(sys.argv) > 2 else (ROOT / "assets/audio_scaling.png")
        plot_duration_scaling(data, out)
    else:
        out = Path(sys.argv[2]) if len(sys.argv) > 2 else (ROOT / "assets/audio_benchmark_results.png")
        plot_visual_ab(data, out)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
