"""300 DPI Light-Mode Matplotlib benchmark figure generator for mlx-delta-audio.

Clean editorial white-paper aesthetic supporting:
  1. Single-utterance A/B race (`plot_visual_ab`: 2-panel TTFT + Total Reaction)
  2. Multi-duration scaling sweep (`plot_duration_scaling` / `plot_e2b_vs_e4b_scaling`)
  3. Verbose JSON vs. Compact DSL latency optimization chart (`plot_dsl_vs_json`)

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
    """Side-by-side scaling chart comparing Gemma 4 E2B & E4B (Stream O(1) vs Batch linear)."""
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
        ax.set_xlabel("Utterance Duration (25 Hz Audio Tokens)", fontsize=8.8)
        ax.set_ylim(0, global_max * 1.24)
        ax.grid(axis="y", linestyle="-", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Post-Speech TTFT (ms, lower is better)", fontsize=9.5)
    axes[0].legend(loc="upper left", frameon=True, facecolor="#ffffff", edgecolor="#e5e7eb", fontsize=8.2)
    fig.suptitle(
        "mlx-delta-audio: Constant O(1) Post-Speech TTFT Across Utterance Lengths (Apple Silicon MLX)",
        fontsize=11.5,
        fontweight="bold",
        y=0.98,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_dsl_vs_json(
    json_totals_ms: list[float],
    dsl_stream_ms: list[float],
    dsl_batch_ms: list[float],
    labels: list[str],
    out_path: Path,
    *,
    model_label: str = "gemma-4-e2b-it-4bit",
) -> None:
    """Before/After chart comparing Verbose JSON vs Compact Line-DSL on real German voice clips."""
    _style()
    x = np.arange(len(labels))
    w = 0.25
    fig, ax = plt.subplots(figsize=(9.2, 4.3), dpi=300)

    ax.bar(x - w, json_totals_ms, width=w, color="#e5e7eb", edgecolor="#9ca3af", label="Old: Verbose JSON (Stream)")
    ax.bar(x, dsl_batch_ms, width=w, color="#9ca3af", label="New: Compact DSL (Classic Batch)")
    ax.bar(x + w, dsl_stream_ms, width=w, color="#111827", label="New: Compact DSL (Delta Stream)")

    top = max(max(json_totals_ms), max(dsl_batch_ms), max(dsl_stream_ms))
    for i, (jm, bm, sm) in enumerate(zip(json_totals_ms, dsl_batch_ms, dsl_stream_ms)):
        ax.text(i - w, jm + top * 0.02, f"{jm:.0f} ms", ha="center", fontsize=8.2, color="#6b7280")
        ax.text(i, bm + top * 0.02, f"{bm:.0f} ms", ha="center", fontsize=8.2, color="#4b5563")
        ax.text(
            i + w,
            sm + top * 0.02,
            f"{sm:.0f} ms\n({jm / max(sm, 1):.1f}×)",
            ha="center",
            fontsize=8.2,
            fontweight="bold",
            color="#111827",
        )

    ax.set_xticks(x, labels, fontsize=9)
    ax.set_ylabel("Total Post-Speech Reaction Time (ms, lower is better)", fontsize=9.2)
    ax.set_ylim(0, top * 1.26)
    ax.grid(axis="y", linestyle="-", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title(
        f"End-to-End Visual Latency Optimization ({model_label}): Verbose JSON vs. Compact Line-DSL",
        fontsize=10.8,
        fontweight="bold",
        pad=28,
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.12),
        ncol=3,
        frameon=False,
        fontsize=8.4,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_audio_tokens_forecast(report: dict[str, Any], out_path: Path) -> None:
    """Vision-repo-style 2-panel scientific chart: measured O(1) vs super-linear Batch + 60s forecast."""
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#E2E5EA",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 10.0,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.0,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
        "legend.frameon": False,
        "legend.fontsize": 8.8,
        "savefig.dpi": 300,
    })

    C_BLUE = "#4C72B0"
    C_GREEN = "#55A868"
    C_RED = "#C44E52"
    C_ORANGE = "#DD8452"
    C_DARK = "#222222"

    e2b = report["models"]["mlx-community/gemma-4-e2b-it-4bit"]["scaling"]
    e4b = report["models"]["mlx-community/gemma-4-e4b-it-4bit"]["scaling"]

    durs = np.array([r["duration_s"] for r in e4b], dtype=float)
    toks = durs * 25.0  # 25 Hz native audio tokens
    e4b_batch = np.array([r["batch_ttft_ms"] for r in e4b], dtype=float)
    e4b_stream = np.array([r["stream_ttft_ms"] for r in e4b], dtype=float)
    e2b_batch = np.array([r["batch_ttft_ms"] for r in e2b], dtype=float)
    e2b_stream = np.array([r["stream_ttft_ms"] for r in e2b], dtype=float)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 5.1), gridspec_kw={"wspace": 0.25})
    fig.subplots_adjust(left=0.07, right=0.98, top=0.77, bottom=0.14)
    fig.suptitle(
        "Audio Tokens per Utterance vs. Post-Speech TTFT (Measured & Forecast)",
        fontsize=13.5, fontweight="bold", x=0.03, ha="left", y=0.96,
    )
    fig.text(
        0.03, 0.892,
        "Gemma 4 E2B & E4B (4-bit, 25 Hz causal audio tokens) · Apple M4 Pro (48 GB) · Measured 1.5–20 s, Forecast to 60 s",
        fontsize=9.3, color="#555555",
    )

    # Panel (a): Measured E4B Batch vs Delta Stream (1.5s to 20s)
    x = np.arange(len(durs))
    w = 0.36
    b1 = ax1.bar(x - w / 2, e4b_batch, width=w, color=C_RED, edgecolor="#333333", linewidth=0.5, label="Classic Batch (E4B)")
    b2 = ax1.bar(x + w / 2, e4b_stream, width=w, color=C_GREEN, edgecolor="#333333", linewidth=0.5, label="Delta Stream (E4B)")
    for rect, val in zip(b1, e4b_batch):
        ax1.text(rect.get_x() + rect.get_width() / 2, val + 16, f"{val:.0f}", ha="center", va="bottom", fontsize=8.5, color="#444444")
    for rect, val, bm in zip(b2, e4b_stream, e4b_batch):
        ax1.text(
            rect.get_x() + rect.get_width() / 2,
            val + 16,
            f"{val:.0f}ms\n({bm / val:.0f}×)",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color=C_DARK,
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{d:.1f}s\n({int(round(d*25))} tok)" for d in durs], fontsize=8.6)
    ax1.set_ylabel("Post-Speech TTFT (ms)")
    ax1.set_ylim(0, 840)
    ax1.set_title("(a) Measured Post-Speech TTFT (Gemma 4 E4B)", loc="left", pad=8, fontsize=11)
    ax1.grid(axis="y")
    ax1.grid(axis="x", visible=False)
    ax1.legend(loc="upper left")

    # Panel (b): Quadratic O(N^2) Fit & Forecast up to 60s (1,500 audio tokens)
    fit_e4b = np.polyfit(toks, e4b_batch, 2)
    fit_e2b = np.polyfit(toks, e2b_batch, 2)
    xs_meas = np.linspace(toks[0], 500, 120)
    xs_proj = np.linspace(500, 1500, 200)

    e4b_const = float(np.median(e4b_stream))
    e2b_const = float(np.median(e2b_stream))
    y30_e4b = float(np.polyval(fit_e4b, 750.0))
    y60_e4b = float(np.polyval(fit_e4b, 1500.0))
    y60_e2b = float(np.polyval(fit_e2b, 1500.0))

    # Shaded forecast zone
    y_top = max(2350.0, y60_e4b * 1.32)
    ax2.axvspan(500, 1560, color="#F3F5F8", alpha=0.85, zorder=0)
    ax2.axvline(500, color="#959BA6", linestyle=":", linewidth=1.0, zorder=1)
    ax2.text(1510, y_top * 0.92, "Forecast (>20 s / >500 tok)", ha="right", fontsize=8.5, color="#555555", fontweight="bold")

    # E4B Batch: measured + dashed O(N^2) forecast
    ax2.plot(xs_meas, np.polyval(fit_e4b, xs_meas), color=C_RED, linewidth=2.0, label=r"Batch E4B — measured + $O(N^2)$ fit", zorder=2)
    ax2.plot(xs_proj, np.polyval(fit_e4b, xs_proj), color=C_RED, linestyle="--", linewidth=1.8, zorder=2)
    ax2.scatter(toks, e4b_batch, s=52, c=C_RED, edgecolors=C_DARK, linewidth=0.7, zorder=4)

    # E2B Batch: measured + dashed O(N^2) forecast
    ax2.plot(xs_meas, np.polyval(fit_e2b, xs_meas), color=C_BLUE, linewidth=1.8, label=r"Batch E2B — measured + $O(N^2)$ fit", zorder=2)
    ax2.plot(xs_proj, np.polyval(fit_e2b, xs_proj), color=C_BLUE, linestyle="--", linewidth=1.6, zorder=2)
    ax2.scatter(toks, e2b_batch, s=46, c=C_BLUE, edgecolors=C_DARK, linewidth=0.7, zorder=4)

    # Delta Stream O(1) flat lines
    xs_all = np.array([38.0, 1500.0])
    ax2.plot(xs_all, [e4b_const, e4b_const], color=C_GREEN, linewidth=2.2, label=f"Delta Stream E4B — O(1) (~{e4b_const:.0f} ms)", zorder=3)
    ax2.plot(xs_all, [e2b_const, e2b_const], color=C_ORANGE, linewidth=1.8, linestyle="-.", label=f"Delta Stream E2B — O(1) (~{e2b_const:.0f} ms)", zorder=3)
    ax2.scatter(toks, e4b_stream, s=38, c=C_GREEN, edgecolors=C_DARK, linewidth=0.6, zorder=4)

    # Forecast milestone markers at 30s (750 tok) and 60s (1500 tok)
    ax2.scatter([750, 1500], [y30_e4b, y60_e4b], s=58, facecolors="white", edgecolors=C_RED, linewidth=1.8, zorder=5)
    ax2.scatter([1500], [y60_e2b], s=52, facecolors="white", edgecolors=C_BLUE, linewidth=1.6, zorder=5)

    ax2.annotate(
        f"30 s / 750 tok\n~{y30_e4b:.0f} ms ({y30_e4b / e4b_const:.0f}×)",
        xy=(750, y30_e4b), xytext=(690, y30_e4b + 430),
        ha="center", fontsize=8.3, color=C_DARK,
        arrowprops=dict(arrowstyle="-", color="#666666", lw=0.75, shrinkA=2, shrinkB=4),
    )
    ax2.annotate(
        f"E4B 60 s / 1500 tok\n~{y60_e4b:.0f} ms ({y60_e4b / e4b_const:.0f}×)",
        xy=(1500, y60_e4b), xytext=(1160, y60_e4b + 140),
        ha="center", fontsize=8.4, fontweight="bold", color=C_RED,
        arrowprops=dict(arrowstyle="-", color=C_RED, lw=0.8, shrinkA=2, shrinkB=5),
    )
    ax2.annotate(
        f"E2B 60 s: ~{y60_e2b:.0f} ms ({y60_e2b / e2b_const:.0f}×)",
        xy=(1500, y60_e2b), xytext=(1260, 740),
        ha="center", fontsize=8.2, color=C_BLUE,
        arrowprops=dict(arrowstyle="-", color=C_BLUE, lw=0.75, shrinkA=2, shrinkB=5),
    )
    ax2.annotate(
        f"Constant O(1): {e4b_const:.0f} ms",
        xy=(1120, e4b_const), xytext=(1120, 290),
        ha="center", fontsize=8.4, fontweight="bold", color=C_GREEN,
        arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=0.9, shrinkA=2, shrinkB=4),
    )

    ax2.set_xlabel("Audio Tokens per Utterance (N = duration × 25 Hz)")
    ax2.set_ylabel("Post-Speech TTFT (ms)")
    ax2.set_xlim(0, 1560)
    ax2.set_ylim(-60, y_top)
    ax2.set_title(r"(b) Scaling Forecast: $O(1)$ Stream vs. Super-Linear Batch", loc="left", pad=8, fontsize=10.8)
    ax2.legend(loc="upper left", fontsize=8.2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.22)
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
