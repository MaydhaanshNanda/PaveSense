"""
RoadML Phase (d): Error Analysis & Failure Taxonomy

Runs inference on configs/splits/india_test.txt, matches predictions against ground-truth
YOLO boxes at IoU >= 0.5, and exports up to 24 side-by-side failure images:
  - 8 False Negatives (missed ground-truth damage)
  - 8 False Positives (spurious boxes on clean background images)
  - 8 Class Confusions / localization misses

Saves:
  - outputs/failure_cases/<type>_<image_stem>.png
  - outputs/failure_cases/failure_taxonomy.md (blank 'Hypothesized Cause' column for visual review)

Usage:
  .venv/bin/python scripts/error_analysis.py --smoke-test
  .venv/bin/python scripts/error_analysis.py --weights outputs/runs/E5_india_full_s42/weights/last.pt --conf 0.25
"""

import argparse
import os
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parent.parent
TEST_MANIFEST = REPO_ROOT / "configs" / "splits" / "india_test.txt"
DEFAULT_WEIGHTS = REPO_ROOT / "outputs" / "runs" / "E5_india_full_s42" / "weights" / "last.pt"
OUT_DIR = REPO_ROOT / "outputs" / "failure_cases"

CLASS_NAMES = {0: "D00", 1: "D10", 2: "D20", 3: "D40"}


def compute_iou(box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]) -> float:
    """Compute IoU between two xyxy boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return inter / max(area_a + area_b - inter, 1e-9)


def load_gt_boxes(img_abs_path: str, img_w: int, img_h: int) -> list[dict]:
    """Load YOLO ground-truth boxes by replacing /images/ with /labels/ on the symlink path."""
    label_path = img_abs_path.replace(f"{os.sep}images{os.sep}", f"{os.sep}labels{os.sep}")
    label_path = str(Path(label_path).with_suffix(".txt"))
    boxes = []
    if not os.path.exists(label_path):
        return boxes
    for line in Path(label_path).read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cid = int(parts[0])
        xc, yc, w, h = map(float, parts[1:])
        x1 = (xc - w / 2.0) * img_w
        y1 = (yc - h / 2.0) * img_h
        x2 = (xc + w / 2.0) * img_w
        y2 = (yc + h / 2.0) * img_h
        boxes.append({"cls": cid, "xyxy": (x1, y1, x2, y2)})
    return boxes


def render_side_by_side(img_path: str, gt_boxes: list[dict], pred_boxes: list[dict], out_path: Path) -> None:
    """Save a side-by-side image: Left = GT (green), Right = Predictions (red/orange)."""
    base = Image.open(img_path).convert("RGB")
    w, h = base.size

    left = base.copy()
    dl = ImageDraw.Draw(left)
    for b in gt_boxes:
        x1, y1, x2, y2 = b["xyxy"]
        label = CLASS_NAMES.get(b["cls"], str(b["cls"]))
        dl.rectangle([x1, y1, x2, y2], outline=(0, 220, 0), width=3)
        dl.text((x1 + 4, max(2, y1 - 14)), f"GT:{label}", fill=(0, 255, 0))

    right = base.copy()
    dr = ImageDraw.Draw(right)
    for b in pred_boxes:
        x1, y1, x2, y2 = b["xyxy"]
        label = CLASS_NAMES.get(b["cls"], str(b["cls"]))
        color = (255, 60, 0) if b["conf"] >= 0.5 else (255, 165, 0)
        dr.rectangle([x1, y1, x2, y2], outline=color, width=3)
        dr.text((x1 + 4, max(2, y1 - 14)), f"{label} {b['conf']:.2f}", fill=color)

    canvas = Image.new("RGB", (w * 2 + 8, h + 26), (25, 25, 25))
    dc = ImageDraw.Draw(canvas)
    dc.text((10, 6), "GROUND TRUTH (green)", fill=(120, 255, 120))
    dc.text((w + 18, 6), "PREDICTIONS (red/orange)", fill=(255, 180, 100))
    canvas.paste(left, (0, 26))
    canvas.paste(right, (w + 8, 26))
    canvas.save(out_path)


def analyze_images(weights_path: str, img_lines: list[str], conf: float, out_dir: Path, max_per_bucket: int = 8) -> int:
    """Run inference, bucket errors into FN / FP / confusion_or_loc, export PNGs and taxonomy markdown."""
    out_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(weights_path)

    buckets = {"false_negative": [], "false_positive": [], "confusion_or_loc": []}
    for rel in img_lines:
        # Use os.path.abspath (NOT Path.resolve()) so symlinks under data/yolo/india/images/ stay intact.
        img_abs = os.path.abspath(REPO_ROOT / rel) if not os.path.isabs(rel) else rel
        if not os.path.exists(img_abs):
            continue

        with Image.open(img_abs) as im:
            img_w, img_h = im.size
        gt_boxes = load_gt_boxes(img_abs, img_w, img_h)

        res = model.predict(source=img_abs, conf=conf, imgsz=640, verbose=False)[0]
        pred_boxes = []
        if res.boxes is not None and len(res.boxes) > 0:
            for xyxy, cls_id, c in zip(
                res.boxes.xyxy.cpu().tolist(),
                res.boxes.cls.cpu().tolist(),
                res.boxes.conf.cpu().tolist(),
            ):
                pred_boxes.append({"cls": int(cls_id), "conf": float(c), "xyxy": tuple(xyxy)})

        # Match predictions to GT boxes at IoU >= 0.5
        matched_gt = set()
        class_confusion = False
        loc_miss = False
        for p in pred_boxes:
            best_iou, best_gi = 0.0, -1
            for gi, g in enumerate(gt_boxes):
                if gi in matched_gt:
                    continue
                iou = compute_iou(p["xyxy"], g["xyxy"])
                if iou > best_iou:
                    best_iou, best_gi = iou, gi
            if best_iou >= 0.5 and best_gi >= 0:
                matched_gt.add(best_gi)
                if gt_boxes[best_gi]["cls"] != p["cls"]:
                    class_confusion = True
            elif 0.1 <= best_iou < 0.5:
                loc_miss = True

        item = {"img_abs": img_abs, "stem": Path(img_abs).stem, "gt": gt_boxes, "pred": pred_boxes}
        if not gt_boxes and pred_boxes:
            buckets["false_positive"].append(item)
        elif gt_boxes and (class_confusion or loc_miss):
            buckets["confusion_or_loc"].append(item)
        elif len(matched_gt) < len(gt_boxes):
            buckets["false_negative"].append(item)

    # Select up to 8 per bucket (target 24 total)
    selected = []
    for err_type in ("false_negative", "false_positive", "confusion_or_loc"):
        for item in buckets[err_type][:max_per_bucket]:
            selected.append((err_type, item))

    # Render PNGs and write taxonomy table
    lines = [
        "# RoadML Error Analysis — Failure Taxonomy",
        "",
        f"- Weights: `{weights_path}`",
        f"- Confidence threshold: `{conf}`",
        f"- Total exported cases: **{len(selected)}**",
        "",
        "| Image | Error Type | GT Classes | Predicted Classes | Hypothesized Cause (for visual review) |",
        "|---|---|---|---|---|",
    ]
    for err_type, item in selected:
        fname = f"{err_type}_{item['stem']}.png"
        render_side_by_side(item["img_abs"], item["gt"], item["pred"], out_dir / fname)
        gt_str = ", ".join(sorted({CLASS_NAMES.get(b["cls"], str(b["cls"])) for b in item["gt"]})) or "None (bg)"
        pred_str = ", ".join(f"{CLASS_NAMES.get(b['cls'], str(b['cls']))} ({b['conf']:.2f})" for b in item["pred"]) or "None"
        lines.append(f"| `{fname}` | `{err_type}` | {gt_str} | {pred_str} |  |")

    (out_dir / "failure_taxonomy.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(selected)


def run_smoke_test() -> None:
    """Run error_analysis.py on 15 test images with yolo26n.pt inside a temp directory."""
    all_lines = [l.strip() for l in TEST_MANIFEST.read_text(encoding="utf-8").splitlines() if l.strip()]
    sample_lines = all_lines[:15]

    with tempfile.TemporaryDirectory(prefix="roadml_err_smoke_") as tmp:
        out_dir = Path(tmp) / "failure_cases"
        count = analyze_images("yolo26n.pt", sample_lines, conf=0.05, out_dir=out_dir, max_per_bucket=8)
        tax_path = out_dir / "failure_taxonomy.md"
        pngs = list(out_dir.glob("*.png"))
        assert tax_path.exists(), "Missing failure_taxonomy.md"
        print(f"[SMOKE TEST PASSED] error_analysis.py exported {count} side-by-side PNGs ({len(pngs)} files) + failure_taxonomy.md (temp dir cleaned up).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export side-by-side failure cases and taxonomy markdown.")
    parser.add_argument("--weights", type=str, default=str(DEFAULT_WEIGHTS), help="Path to trained weights (.pt)")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--smoke-test", action="store_true", help="Run isolated smoke test on 15 images.")
    args = parser.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return

    if not Path(args.weights).exists():
        raise FileNotFoundError(f"Weights not found: {args.weights}")

    img_lines = [l.strip() for l in TEST_MANIFEST.read_text(encoding="utf-8").splitlines() if l.strip()]
    count = analyze_images(args.weights, img_lines, conf=args.conf, out_dir=OUT_DIR, max_per_bucket=8)
    print(f"Exported {count} failure cases to {OUT_DIR} and wrote failure_taxonomy.md.")


if __name__ == "__main__":
    main()
