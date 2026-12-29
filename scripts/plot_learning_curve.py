"""
RoadML Phase (d): Learning Curve Plotter

Reads outputs/metrics/results_summary.csv and plots outputs/figures/learning_curve.png:
  - X-axis: labelled Indian images (0, 100, 500, 1000, 5394) using evenly spaced categories.
  - Primary solid line: 3-class mAP (D00, D20, D40 — excludes rare D10).
  - Secondary thinner line: 4-class mAP (includes D10).
  - Error bars (mean ± std) at 100 and 500 across the 3 seeds.
  - Horizontal dashed line: E0 India-only full baseline.

Usage:
  .venv/bin/python scripts/plot_learning_curve.py --smoke-test
  .venv/bin/python scripts/plot_learning_curve.py
"""

import argparse
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless macOS/Linux
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = REPO_ROOT / "outputs" / "metrics" / "results_summary.csv"
OUT_PATH = REPO_ROOT / "outputs" / "figures" / "learning_curve.png"

X_LABELS = ["0\n(Japan only)", "100", "500", "1,000", "5,394\n(Full)"]
X_GROUPS = [
    ("E1_japan", False),
    ("E2_india_100_", True),
    ("E3_india_500_", True),
    ("E4_india_1000_s42", False),
    ("E5_india_full_s42", False),
]


def _collect_series(df: pd.DataFrame, col: str) -> tuple[list[float], list[float], list[float]]:
    """Return (x_positions, means, stds) for the available points in X_GROUPS."""
    xs, means, stds = [], [], []
    for i, (key, is_prefix) in enumerate(X_GROUPS):
        sub = df[df["experiment"].str.startswith(key)] if is_prefix else df[df["experiment"] == key]
        if sub.empty:
            continue
        xs.append(i)
        means.append(float(sub[col].mean()))
        stds.append(float(sub[col].std()) if len(sub) >= 2 else 0.0)
    return xs, means, stds


def make_learning_curve(df: pd.DataFrame, out_path: Path) -> None:
    """Render side-by-side mAP@0.5 and mAP@0.5:0.95 learning curves."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=150)

    e0_row = df[df["experiment"] == "E0_india_full"]

    panels = [
        ("map50_3class", "map50_4class", "India Test mAP@0.5"),
        ("map50_95_3class", "map50_95_4class", "India Test mAP@0.5:0.95"),
    ]

    for ax, (col3, col4, title) in zip(axes, panels):
        x3, m3, s3 = _collect_series(df, col3)
        x4, m4, s4 = _collect_series(df, col4)

        if x3:
            ax.errorbar(
                x3, m3, yerr=s3,
                fmt="-o", linewidth=2.4, capsize=4, markersize=6,
                color="#1f77b4", label="3-class mAP (D00, D20, D40)",
            )
        if x4:
            ax.errorbar(
                x4, m4, yerr=s4,
                fmt="--s", linewidth=1.2, capsize=3, markersize=4.5,
                color="#ff7f0e", alpha=0.85, label="4-class mAP (incl. rare D10)",
            )

        if not e0_row.empty:
            e0_val = float(e0_row.iloc[0][col3])
            ax.axhline(
                e0_val, linestyle=":", linewidth=1.8, color="#2ca02c",
                label=f"E0 India-only full (3-cls: {e0_val:.3f})",
            )

        ax.set_xticks(range(len(X_LABELS)))
        ax.set_xticklabels(X_LABELS, fontsize=9)
        ax.set_xlabel("Labelled Indian Training Images", fontsize=10)
        ax.set_ylabel("mAP", fontsize=10)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=8, loc="lower right")

    fig.suptitle("RoadML Transfer Learning: Japan → India", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def run_smoke_test() -> None:
    """Test plotting with in-memory dummy rows into a temporary PNG, then delete it."""
    dummy_rows = [
        {"experiment": "E1_japan", "map50_3class": 0.25, "map50_4class": 0.19, "map50_95_3class": 0.12, "map50_95_4class": 0.09},
        {"experiment": "E2_india_100_s42", "map50_3class": 0.34, "map50_4class": 0.26, "map50_95_3class": 0.16, "map50_95_4class": 0.12},
        {"experiment": "E2_india_100_s101", "map50_3class": 0.36, "map50_4class": 0.27, "map50_95_3class": 0.17, "map50_95_4class": 0.13},
        {"experiment": "E2_india_100_s202", "map50_3class": 0.32, "map50_4class": 0.24, "map50_95_3class": 0.15, "map50_95_4class": 0.11},
        {"experiment": "E3_india_500_s42", "map50_3class": 0.45, "map50_4class": 0.34, "map50_95_3class": 0.22, "map50_95_4class": 0.17},
        {"experiment": "E3_india_500_s101", "map50_3class": 0.47, "map50_4class": 0.36, "map50_95_3class": 0.23, "map50_95_4class": 0.18},
        {"experiment": "E3_india_500_s202", "map50_3class": 0.44, "map50_4class": 0.33, "map50_95_3class": 0.21, "map50_95_4class": 0.16},
        {"experiment": "E4_india_1000_s42", "map50_3class": 0.51, "map50_4class": 0.39, "map50_95_3class": 0.25, "map50_95_4class": 0.19},
        {"experiment": "E5_india_full_s42", "map50_3class": 0.58, "map50_4class": 0.44, "map50_95_3class": 0.29, "map50_95_4class": 0.22},
        {"experiment": "E0_india_full", "map50_3class": 0.56, "map50_4class": 0.42, "map50_95_3class": 0.28, "map50_95_4class": 0.21},
    ]
    df = pd.DataFrame(dummy_rows)
    with tempfile.TemporaryDirectory(prefix="roadml_plot_smoke_") as tmp:
        tmp_png = Path(tmp) / "learning_curve_smoke.png"
        make_learning_curve(df, tmp_png)
        assert tmp_png.exists() and tmp_png.stat().st_size > 10_000, "Temp plot PNG missing or too small."
        print(f"[SMOKE TEST PASSED] plot_learning_curve.py rendered {tmp_png.stat().st_size} bytes (temp PNG deleted).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot RoadML learning curves from results_summary.csv.")
    parser.add_argument("--csv", type=Path, default=CSV_PATH, help="Path to results_summary.csv")
    parser.add_argument("--out", type=Path, default=OUT_PATH, help="Output PNG path")
    parser.add_argument("--smoke-test", action="store_true", help="Test plotting with dummy data in temp dir.")
    args = parser.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return

    if not args.csv.exists():
        raise FileNotFoundError(f"Results CSV not found: {args.csv}. Run scripts/evaluate_all.py first.")

    df = pd.read_csv(args.csv)
    make_learning_curve(df, args.out)
    print(f"Saved learning curve to {args.out}")


if __name__ == "__main__":
    main()
