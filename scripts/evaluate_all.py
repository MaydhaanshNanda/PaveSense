"""
RoadML Phase (d): Locked India Test-Set Evaluation

Evaluates every available outputs/runs/<exp>/weights/last.pt (listed in configs/experiments.yaml)
on the locked test manifest configs/splits/india_test.txt at imgsz=640.

Outputs:
  - outputs/metrics/results_summary.csv
  - outputs/metrics/results_summary.md (with mean ± std across 3 seeds for E2 and E3)
  - outputs/figures/confusion_matrices/<exp>_confusion_matrix.png (for E0, E1, E4, E5)

Usage:
  .venv/bin/python scripts/evaluate_all.py --smoke-test
  .venv/bin/python scripts/evaluate_all.py --device auto
"""

import argparse
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parent.parent
EXPERIMENTS_YAML = REPO_ROOT / "configs" / "experiments.yaml"
TEST_MANIFEST = REPO_ROOT / "configs" / "splits" / "india_test.txt"
RUNS_DIR = REPO_ROOT / "outputs" / "runs"
METRICS_DIR = REPO_ROOT / "outputs" / "metrics"
CM_DIR = REPO_ROOT / "outputs" / "figures" / "confusion_matrices"

CLASS_NAMES = {0: "D00", 1: "D10", 2: "D20", 3: "D40"}
THREE_CLASS_IDS = [0, 2, 3]  # D00, D20, D40 (excludes rare D10)
CM_EXPERIMENTS = {"E0_india_full", "E1_japan", "E4_india_1000_s42", "E5_india_full_s42"}


def get_device(requested: str) -> str:
    """Resolve 'auto' to CUDA GPU '0' if available, else 'cpu'."""
    if requested != "auto":
        return requested
    return "0" if torch.cuda.is_available() else "cpu"


def build_test_dataset_yaml(manifest_lines: list[str], tmp_dir: Path) -> Path:
    """
    Write a temp manifest + dataset YAML using os.path.abspath (NOT Path.resolve())
    so data/yolo/india/images/ symlinks stay intact and Ultralytics finds data/yolo/india/labels/.
    """
    tmp_manifest = tmp_dir / "india_test_abs.txt"
    abs_lines = [
        os.path.abspath(REPO_ROOT / line) if not os.path.isabs(line) else line
        for line in manifest_lines
    ]
    tmp_manifest.write_text("\n".join(abs_lines) + "\n", encoding="utf-8")

    tmp_yaml = tmp_dir / "india_test_eval.yaml"
    cfg = {
        "path": str(REPO_ROOT),
        "train": str(tmp_manifest),
        "val": str(tmp_manifest),
        "test": str(tmp_manifest),
        "names": CLASS_NAMES,
    }
    tmp_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return tmp_yaml


def extract_metrics_row(exp_name: str, val_results) -> dict:
    """Extract 4-class mAP, 3-class mAP (no D10), and per-class metrics from Ultralytics val()."""
    box = val_results.box
    # Per-class arrays are aligned to box.ap_class_index (some classes may be absent in tiny smoke tests).
    ap_idx = list(map(int, getattr(box, "ap_class_index", [])))
    p_arr = getattr(box, "p", np.zeros(len(ap_idx)))
    r_arr = getattr(box, "r", np.zeros(len(ap_idx)))
    ap50_arr = getattr(box, "ap50", np.zeros(len(ap_idx)))
    ap_arr = getattr(box, "ap", np.zeros(len(ap_idx)))

    per_class = {cid: {"p": 0.0, "r": 0.0, "ap50": 0.0, "ap50_95": 0.0} for cid in CLASS_NAMES}
    for i, cid in enumerate(ap_idx):
        if cid in per_class:
            per_class[cid] = {
                "p": float(p_arr[i]),
                "r": float(r_arr[i]),
                "ap50": float(ap50_arr[i]),
                "ap50_95": float(ap_arr[i]),
            }

    map50_4 = float(getattr(box, "map50", 0.0))
    map50_95_4 = float(getattr(box, "map", 0.0))
    map50_3 = float(np.mean([per_class[c]["ap50"] for c in THREE_CLASS_IDS]))
    map50_95_3 = float(np.mean([per_class[c]["ap50_95"] for c in THREE_CLASS_IDS]))

    row = {
        "experiment": exp_name,
        "map50_4class": round(map50_4, 4),
        "map50_95_4class": round(map50_95_4, 4),
        "map50_3class": round(map50_3, 4),
        "map50_95_3class": round(map50_95_3, 4),
    }
    for cid, cname in CLASS_NAMES.items():
        row[f"{cname}_P"] = round(per_class[cid]["p"], 4)
        row[f"{cname}_R"] = round(per_class[cid]["r"], 4)
        row[f"{cname}_AP50"] = round(per_class[cid]["ap50"], 4)
        row[f"{cname}_AP50_95"] = round(per_class[cid]["ap50_95"], 4)
    return row


def evaluate_one(
    exp_name: str,
    weights_path: str,
    dataset_yaml: Path,
    device: str,
    val_project: Path,
    save_cm_to: Path | None = None,
) -> dict:
    """Run model.val() on the test split and optionally copy the confusion matrix PNG."""
    print(f"\n=== Evaluating {exp_name} ({weights_path}) ===")
    model = YOLO(weights_path)
    results = model.val(
        data=str(dataset_yaml),
        split="test",
        imgsz=640,
        device=device,
        project=str(val_project),
        name=exp_name,
        exist_ok=True,
        plots=True,
        verbose=False,
    )
    row = extract_metrics_row(exp_name, results)

    if save_cm_to is not None and exp_name in CM_EXPERIMENTS:
        cm_src = Path(results.save_dir) / "confusion_matrix_normalized.png"
        if not cm_src.exists():
            cm_src = Path(results.save_dir) / "confusion_matrix.png"
        if cm_src.exists():
            save_cm_to.mkdir(parents=True, exist_ok=True)
            shutil.copy2(cm_src, save_cm_to / f"{exp_name}_confusion_matrix.png")

    return row


def format_markdown_summary(df: pd.DataFrame) -> str:
    """Build a clean Markdown results table plus mean ± std rows for E2 (100) and E3 (500)."""
    cols = [
        "experiment",
        "map50_3class",
        "map50_95_3class",
        "map50_4class",
        "map50_95_4class",
        "D00_AP50",
        "D10_AP50",
        "D20_AP50",
        "D40_AP50",
    ]
    header = "| " + " | ".join(cols) + " |"
    sep = "|" + "|".join(["---"] * len(cols)) + "|"
    lines = [
        "# RoadML Locked India Test-Set Results",
        "",
        "Primary metric: **3-class mAP** (`D00`, `D20`, `D40` — excludes rare `D10` with only 18 test boxes).",
        "",
        header,
        sep,
    ]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")

    # Aggregate 3-seed summary for E2_india_100_* and E3_india_500_*
    agg_rows = []
    for prefix, label in [("E2_india_100_", "E2_india_100 (mean ± std)"), ("E3_india_500_", "E3_india_500 (mean ± std)")]:
        sub = df[df["experiment"].str.startswith(prefix)]
        if len(sub) >= 2:
            agg_rows.append(
                f"| {label} | "
                f"{sub['map50_3class'].mean():.4f} ± {sub['map50_3class'].std():.4f} | "
                f"{sub['map50_95_3class'].mean():.4f} ± {sub['map50_95_3class'].std():.4f} | "
                f"{sub['map50_4class'].mean():.4f} ± {sub['map50_4class'].std():.4f} | "
                f"{sub['map50_95_4class'].mean():.4f} ± {sub['map50_95_4class'].std():.4f} |"
            )

    if agg_rows:
        lines.extend([
            "",
            "## Multi-Seed Summary (3 seeds: 42, 101, 202)",
            "",
            "| Group | 3-class mAP@0.5 | 3-class mAP@0.5:0.95 | 4-class mAP@0.5 | 4-class mAP@0.5:0.95 |",
            "|---|---|---|---|---|",
            *agg_rows,
        ])
    return "\n".join(lines) + "\n"


def run_smoke_test(device: str) -> None:
    """Test evaluation pipeline using yolo26n.pt on 10 test images inside a temp folder."""
    all_lines = [l.strip() for l in TEST_MANIFEST.read_text(encoding="utf-8").splitlines() if l.strip()]
    sample_lines = all_lines[:10]

    with tempfile.TemporaryDirectory(prefix="roadml_eval_smoke_") as tmp:
        tmp_path = Path(tmp)
        dataset_yaml = build_test_dataset_yaml(sample_lines, tmp_path)
        row = evaluate_one(
            exp_name="smoke_yolo26n",
            weights_path="yolo26n.pt",
            dataset_yaml=dataset_yaml,
            device=device,
            val_project=tmp_path / "val_runs",
            save_cm_to=None,
        )
        df = pd.DataFrame([row])
        expected_cols = [
            "experiment", "map50_4class", "map50_95_4class", "map50_3class", "map50_95_3class",
            "D00_P", "D00_R", "D00_AP50", "D00_AP50_95",
            "D10_P", "D10_R", "D10_AP50", "D10_AP50_95",
            "D20_P", "D20_R", "D20_AP50", "D20_AP50_95",
            "D40_P", "D40_R", "D40_AP50", "D40_AP50_95",
        ]
        for col in expected_cols:
            assert col in df.columns, f"Missing column: {col}"
        _ = format_markdown_summary(df)
        print(f"\n[SMOKE TEST PASSED] evaluate_all.py verified {len(expected_cols)} columns on 10 images (temp dir cleaned up).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained RoadML models on locked India test set.")
    parser.add_argument("--device", type=str, default="auto", help="Device: 'auto', '0', 'cpu', etc.")
    parser.add_argument("--smoke-test", action="store_true", help="Run isolated smoke test on 10 images.")
    args = parser.parse_args()

    device = get_device(args.device)
    if args.smoke_test:
        run_smoke_test(device)
        return

    with open(EXPERIMENTS_YAML, "r", encoding="utf-8") as f:
        experiments = yaml.safe_load(f)["experiments"]

    manifest_lines = [l.strip() for l in TEST_MANIFEST.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = []

    with tempfile.TemporaryDirectory(prefix="roadml_eval_") as tmp:
        tmp_path = Path(tmp)
        dataset_yaml = build_test_dataset_yaml(manifest_lines, tmp_path)

        for exp_name in experiments.keys():
            weights = RUNS_DIR / exp_name / "weights" / "last.pt"
            if not weights.exists():
                print(f"[SKIP] {exp_name}: {weights} not found.")
                continue
            row = evaluate_one(
                exp_name=exp_name,
                weights_path=str(weights),
                dataset_yaml=dataset_yaml,
                device=device,
                val_project=tmp_path / "val_runs",
                save_cm_to=CM_DIR,
            )
            rows.append(row)

    if not rows:
        print("No trained weights found under outputs/runs/. Nothing saved.")
        return

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    csv_path = METRICS_DIR / "results_summary.csv"
    md_path = METRICS_DIR / "results_summary.md"
    df.to_csv(csv_path, index=False)
    md_path.write_text(format_markdown_summary(df), encoding="utf-8")
    print(f"\nSaved {csv_path} and {md_path} ({len(rows)} models evaluated).")


if __name__ == "__main__":
    main()
