"""Copy a trained experiment's checkpoint to models/roadml_best.pt for the Gradio demo."""

import argparse
import shutil
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export a trained RoadML run's weights to models/roadml_best.pt"
    )
    parser.add_argument(
        "--exp",
        required=True,
        help="Experiment folder name inside outputs/runs/ (e.g., E5_india_full_s42)",
    )
    args = parser.parse_args()

    src = Path("outputs/runs") / args.exp / "weights" / "last.pt"
    if not src.exists():
        raise FileNotFoundError(
            f"Could not find weights at {src}. Check the experiment name and try again."
        )

    dst = Path("models/roadml_best.pt")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)

    size_mb = dst.stat().st_size / (1024 * 1024)
    print(f"Copied {src} -> {dst} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
