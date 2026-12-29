"""
RoadML Phase (c): Controlled YOLO Training Pipeline

Runs one or all experiments defined in configs/experiments.yaml using Ultralytics YOLO.
Always saves weights/last.pt and writes run_metadata.json with full reproducibility details.

Usage:
  .venv/bin/python scripts/train_experiment.py --smoke-test
  .venv/bin/python scripts/train_experiment.py --exp E1_japan --device auto
  .venv/bin/python scripts/train_experiment.py --all --skip-existing
"""

import argparse
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import torch
import ultralytics
import yaml
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = REPO_ROOT / "configs" / "experiments.yaml"
RUNS_DIR = REPO_ROOT / "outputs" / "runs"


def get_device(requested: str) -> str:
    """Resolve 'auto' to CUDA GPU '0' if available, otherwise 'cpu'."""
    if requested != "auto":
        return requested
    return "0" if torch.cuda.is_available() else "cpu"


def get_gpu_name(device: str) -> str:
    """Return a readable GPU name, or 'CPU' when training on CPU."""
    if device == "cpu" or not torch.cuda.is_available():
        return "CPU"
    try:
        idx = int(device.split(",")[0])
        return torch.cuda.get_device_name(idx)
    except Exception:
        return torch.cuda.get_device_name(0)


def get_git_commit() -> str:
    """Return the current git commit hash, or 'unknown' if unavailable."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def load_experiments_config() -> tuple[dict, dict]:
    """Load common settings and the ordered experiments dict from configs/experiments.yaml."""
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data["common"], data["experiments"]


def build_resolved_dataset_yaml(dataset_yaml_path: Path, tmp_dir: Path) -> Path:
    """
    Create a temporary dataset YAML with absolute paths so Ultralytics resolves
    the dataset and split manifests identically on macOS and Linux/Kaggle.
    """
    with open(dataset_yaml_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    resolved = dict(cfg)
    resolved["path"] = str(REPO_ROOT.resolve())

    for split_key in ("train", "val", "test"):
        val = cfg.get(split_key)
        if not val:
            continue
        src_manifest = REPO_ROOT / val
        if not src_manifest.exists():
            raise FileNotFoundError(f"Split manifest not found: {src_manifest}")
        # Write absolute symlink paths (NOT .resolve()) so Ultralytics keeps data/yolo/*/images/
        # and finds matching labels under data/yolo/*/labels/ instead of dereferencing to data/extracted/.
        tmp_manifest = tmp_dir / f"{dataset_yaml_path.stem}_{split_key}.txt"
        lines = [line.strip() for line in src_manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
        abs_lines = [os.path.abspath(REPO_ROOT / line) if not os.path.isabs(line) else line for line in lines]
        tmp_manifest.write_text("\n".join(abs_lines) + "\n", encoding="utf-8")
        resolved[split_key] = str(tmp_manifest)

    out_yaml = tmp_dir / f"{dataset_yaml_path.stem}_resolved.yaml"
    with open(out_yaml, "w", encoding="utf-8") as f:
        yaml.safe_dump(resolved, f, sort_keys=False)
    return out_yaml


def save_run_metadata(
    run_dir: Path,
    exp_name: str,
    hyperparams: dict,
    base_weights: str,
    duration_sec: float,
    device: str,
) -> Path:
    """Write run_metadata.json with exact settings and environment info."""
    metadata = {
        "experiment": exp_name,
        "base_weights": base_weights,
        "seed": hyperparams.get("seed"),
        "hyperparameters": hyperparams,
        "training_duration_sec": round(duration_sec, 2),
        "device": device,
        "gpu_name": get_gpu_name(device),
        "ultralytics_version": ultralytics.__version__,
        "git_commit": get_git_commit(),
    }
    meta_path = run_dir / "run_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return meta_path


def run_single_experiment(
    exp_name: str,
    common_cfg: dict,
    exp_cfg: dict,
    device: str,
    skip_existing: bool = False,
) -> None:
    """Train one experiment from configs/experiments.yaml."""
    run_dir = RUNS_DIR / exp_name
    last_pt = run_dir / "weights" / "last.pt"

    if skip_existing and last_pt.exists():
        print(f"[SKIP] {exp_name}: {last_pt} already exists.")
        return

    base_weights_str = exp_cfg["base_weights"]
    base_weights_path = REPO_ROOT / base_weights_str
    # Allow pretrained Ultralytics model names like 'yolo26n.pt' to auto-download.
    model_arg = str(base_weights_path) if base_weights_path.exists() else base_weights_str

    dataset_yaml = REPO_ROOT / exp_cfg["dataset"]
    if not dataset_yaml.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {dataset_yaml}")

    hyperparams = {
        **common_cfg,
        "epochs": exp_cfg["epochs"],
        "batch": exp_cfg["batch"],
        "lr0": exp_cfg["lr0"],
        "val": exp_cfg["val"],
        "seed": exp_cfg["seed"],
    }

    print(f"\n=== Training {exp_name} ===")
    print(f"  base_weights : {model_arg}")
    print(f"  dataset      : {dataset_yaml}")
    print(f"  device       : {device} ({get_gpu_name(device)})")
    print(f"  hyperparams  : {hyperparams}")

    with tempfile.TemporaryDirectory(prefix=f"roadml_{exp_name}_") as tmp:
        resolved_yaml = build_resolved_dataset_yaml(dataset_yaml, Path(tmp))

        t0 = time.time()
        model = YOLO(model_arg)
        model.train(
            data=str(resolved_yaml),
            project=str(RUNS_DIR),
            name=exp_name,
            exist_ok=True,
            device=device,
            imgsz=hyperparams["imgsz"],
            optimizer=hyperparams.get("optimizer", "SGD"),
            epochs=hyperparams["epochs"],
            batch=hyperparams["batch"],
            lr0=hyperparams["lr0"],
            cos_lr=hyperparams["cos_lr"],
            patience=hyperparams["patience"],
            save_period=hyperparams["save_period"],
            workers=hyperparams["workers"],
            deterministic=hyperparams["deterministic"],
            val=hyperparams["val"],
            seed=hyperparams["seed"],
        )
        duration = time.time() - t0

    meta_path = save_run_metadata(
        run_dir=run_dir,
        exp_name=exp_name,
        hyperparams=hyperparams,
        base_weights=base_weights_str,
        duration_sec=duration,
        device=device,
    )
    print(f"[DONE] {exp_name} in {duration:.1f}s -> {last_pt} | {meta_path}")


def run_smoke_test(common_cfg: dict, device: str) -> None:
    """
    Fast 1-epoch smoke test on 10 images from configs/splits/india_100_s42.txt.
    Verifies Ultralytics path resolution, training, last.pt, and run_metadata.json,
    then removes all temporary smoke-test artifacts.
    """
    src_manifest = REPO_ROOT / "configs" / "splits" / "india_100_s42.txt"
    if not src_manifest.exists():
        raise FileNotFoundError(f"Smoke-test source manifest missing: {src_manifest}")

    lines = [line.strip() for line in src_manifest.read_text(encoding="utf-8").splitlines() if line.strip()][:10]
    smoke_name = "_smoke_test"
    smoke_run_dir = RUNS_DIR / smoke_name

    print(f"\n=== Running 1-epoch --smoke-test on {len(lines)} images (device={device}) ===")
    with tempfile.TemporaryDirectory(prefix="roadml_smoke_") as tmp:
        tmp_path = Path(tmp)
        tmp_manifest = tmp_path / "smoke_10.txt"
        # Preserve symlink path (do NOT call .resolve()) so Ultralytics finds data/yolo/india/labels/.
        abs_lines = [os.path.abspath(REPO_ROOT / line) for line in lines]
        tmp_manifest.write_text("\n".join(abs_lines) + "\n", encoding="utf-8")

        tmp_yaml = tmp_path / "smoke_dataset.yaml"
        yaml_content = {
            "path": str(REPO_ROOT.resolve()),
            "train": str(tmp_manifest),
            "val": str(tmp_manifest),
            "names": {0: "D00", 1: "D10", 2: "D20", 3: "D40"},
        }
        tmp_yaml.write_text(yaml.safe_dump(yaml_content, sort_keys=False), encoding="utf-8")

        t0 = time.time()
        model = YOLO("yolo26n.pt")
        model.train(
            data=str(tmp_yaml),
            project=str(RUNS_DIR),
            name=smoke_name,
            exist_ok=True,
            device=device,
            imgsz=common_cfg["imgsz"],
            optimizer=common_cfg.get("optimizer", "SGD"),
            epochs=1,
            batch=2,
            lr0=0.01,
            cos_lr=True,
            patience=0,
            save_period=-1,
            workers=0,
            deterministic=True,
            val=False,
            seed=42,
        )
        duration = time.time() - t0

    meta_path = save_run_metadata(
        run_dir=smoke_run_dir,
        exp_name=smoke_name,
        hyperparams={
            **common_cfg,
            "epochs": 1,
            "batch": 2,
            "lr0": 0.01,
            "val": False,
            "seed": 42,
        },
        base_weights="yolo26n.pt",
        duration_sec=duration,
        device=device,
    )

    last_pt = smoke_run_dir / "weights" / "last.pt"
    assert last_pt.exists(), f"Smoke test failed: missing {last_pt}"
    assert meta_path.exists(), f"Smoke test failed: missing {meta_path}"
    print(f"[SMOKE TEST PASSED] 1 epoch on {len(lines)} images finished in {duration:.1f}s.")
    print(f"  Verified: {last_pt}")
    print(f"  Verified: {meta_path}")

    # Clean up temporary smoke-test directory.
    if smoke_run_dir.exists():
        shutil.rmtree(smoke_run_dir)
        print(f"  Cleaned up: {smoke_run_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="RoadML controlled YOLO training script")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--exp", type=str, help="Run a single experiment name from configs/experiments.yaml")
    group.add_argument("--all", action="store_true", help="Run all experiments in order")
    group.add_argument("--smoke-test", action="store_true", help="Run a 1-epoch smoke test on 10 images")

    parser.add_argument("--device", type=str, default="auto", help="Training device: 'auto', '0', 'cpu', etc.")
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip any experiment whose outputs/runs/<exp>/weights/last.pt already exists",
    )
    args = parser.parse_args()

    common_cfg, experiments = load_experiments_config()
    device = get_device(args.device)

    if args.smoke_test:
        run_smoke_test(common_cfg, device)
        return

    if args.exp:
        if args.exp not in experiments:
            available = ", ".join(experiments.keys())
            raise ValueError(f"Unknown experiment '{args.exp}'. Available: {available}")
        run_single_experiment(args.exp, common_cfg, experiments[args.exp], device, args.skip_existing)
        return

    if args.all:
        for exp_name, exp_cfg in experiments.items():
            run_single_experiment(exp_name, common_cfg, exp_cfg, device, args.skip_existing)


if __name__ == "__main__":
    main()
