#!/usr/bin/env python3
# scripts/analyze_session.py
"""
Post-session analysis.
Usage: python scripts/analyze_session.py logs/session_YYYYMMDD_HHMMSS.csv
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Analyse a recorded session CSV")
    parser.add_argument("csv", help="Path to session CSV file")
    parser.add_argument("--out", default=None,
                        help="Save plot to file instead of showing it")
    args = parser.parse_args()

    path = Path(args.csv)
    if not path.exists():
        print(f"File not found: {path}")
        sys.exit(1)

    df = pd.read_csv(path)
    print(f"Session: {path.name}  ({len(df)} frames)")

    # ── Stats ──────────────────────────────────────────────────────────────
    duration = len(df) / max(df["fps"].mean(), 1)
    print(f"Duration     : {duration:.1f} s")
    print(f"Avg FPS      : {df['fps'].mean():.1f}")
    print(f"EAR mean     : {df['ear_filtered'].mean():.3f} ± "
          f"{df['ear_filtered'].std():.3f}")
    print(f"EAR min      : {df['ear_filtered'].min():.3f}")
    print(f"Max fatigue  : {df['fatigue_score'].max():.1f}")
    closed_pct = df['eyes_closed'].mean() * 100
    yawn_pct   = df['yawning'].mean() * 100
    print(f"Eyes closed  : {closed_pct:.1f}% of frames")
    print(f"Yawning      : {yawn_pct:.1f}% of frames")
    alerts = (df['alert_level'] >= 1).sum()
    print(f"Alert frames : {alerts} ({alerts / len(df) * 100:.1f}%)")

    # ── Plot ───────────────────────────────────────────────────────────────
    t = np.arange(len(df)) / max(df["fps"].mean(), 1)

    fig = plt.figure(figsize=(14, 10))
    fig.suptitle(f"Session Analysis – {path.stem}", fontsize=13, y=0.98)
    gs  = gridspec.GridSpec(4, 1, hspace=0.45)

    # 1 – EAR
    ax1 = fig.add_subplot(gs[0])
    ax1.plot(t, df["ear_avg"],      alpha=0.4, color="steelblue", label="EAR raw")
    ax1.plot(t, df["ear_filtered"], color="blue",  linewidth=1.5, label="EAR filtered")
    ax1.axhline(y=0.25, color="red", linestyle="--", linewidth=1, label="Threshold")
    ax1.fill_between(t, 0, df["ear_filtered"],
                     where=df["eyes_closed"].astype(bool),
                     alpha=0.25, color="red", label="Eyes closed")
    ax1.set_ylabel("EAR"); ax1.set_ylim(0, 0.45)
    ax1.legend(loc="upper right", fontsize=8); ax1.grid(alpha=0.3)
    ax1.set_title("Eye Aspect Ratio (EAR)")

    # 2 – MAR (yawn)
    ax2 = fig.add_subplot(gs[1])
    ax2.plot(t, df["mar"], color="darkorange", linewidth=1.2, label="MAR")
    ax2.axhline(y=0.60, color="red", linestyle="--", linewidth=1, label="Yawn threshold")
    ax2.fill_between(t, 0, df["mar"],
                     where=df["yawning"].astype(bool),
                     alpha=0.25, color="orange", label="Yawning")
    ax2.set_ylabel("MAR"); ax2.set_ylim(0, 1.1)
    ax2.legend(loc="upper right", fontsize=8); ax2.grid(alpha=0.3)
    ax2.set_title("Mouth Aspect Ratio (MAR) / Yawn Detection")

    # 3 – Head pitch
    ax3 = fig.add_subplot(gs[2])
    ax3.plot(t, df["pitch"], color="purple", linewidth=1.0, label="Pitch")
    ax3.axhline(y= 15, color="gray", linestyle=":", linewidth=1)
    ax3.axhline(y=-15, color="gray", linestyle=":", linewidth=1)
    ax3.fill_between(t, df["pitch"].min(), df["pitch"],
                     where=df["head_nodding"].astype(bool),
                     alpha=0.2, color="purple", label="Head nod")
    ax3.set_ylabel("degrees"); ax3.legend(loc="upper right", fontsize=8)
    ax3.grid(alpha=0.3); ax3.set_title("Head Pitch")

    # 4 – Fatigue score
    ax4 = fig.add_subplot(gs[3])
    ax4.fill_between(t, 0, df["fatigue_score"], alpha=0.6,
                     color="crimson", label="Fatigue score")
    ax4.axhline(y=30, color="orange", linestyle="--", linewidth=1, label="Warning (30)")
    ax4.axhline(y=60, color="red",    linestyle="--", linewidth=1, label="Danger  (60)")
    ax4.set_ylabel("Score (0-100)"); ax4.set_ylim(0, 105)
    ax4.legend(loc="upper right", fontsize=8); ax4.grid(alpha=0.3)
    ax4.set_xlabel("Time (s)")
    ax4.set_title("Composite Fatigue Score")

    plt.tight_layout()
    if args.out:
        plt.savefig(args.out, dpi=150)
        print(f"Plot saved to {args.out}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
