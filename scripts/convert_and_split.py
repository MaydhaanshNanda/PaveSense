"""
RoadML Phase (b): Pascal VOC XML -> YOLO Conversion & Leakage-Free Splits

This script prepares the India and Japan road-damage datasets for Ultralytics YOLO:
  1. Converts Pascal VOC XML annotations into normalized YOLO .txt labels under data/yolo/.
  2. Groups near-duplicate images (dHash, Hamming distance <= 4) so no cluster leaks across splits.
  3. Splits India into ~70% train_pool / ~10% val / ~20% locked test (group-aware, stratified).
  4. Splits Japan into 90% train / 10% val (group-aware, seed=42).
  5. Creates nested India subsets from train_pool for transfer-learning experiments:
       - s42 (seed=42): 100 ⊂ 500 ⊂ 1000 ⊂ full_train_pool
       - s101 (seed=101): 100 ⊂ 500
       - s202 (seed=202): 100 ⊂ 500
  6. Saves lightweight relative-path manifests (configs/splits/) and YAML configs (configs/datasets/).
  7. Runs automated assertions, renders visual box sanity checks, and writes outputs/split_summary.md.

Usage:
  .venv/bin/python scripts/convert_and_split.py --sample 10      # Quick test on 10 images per country
  .venv/bin/python scripts/convert_and_split.py                  # Full conversion + splitting
  .venv/bin/python scripts/convert_and_split.py --prepare-only   # Convert only (reuse committed splits on Kaggle)
"""

import argparse
import os
import random
import shutil
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import imagehash
from PIL import Image, ImageDraw

# ---------------------------------------------------------------------------
# Project Configuration
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent

RAW_TRAIN_DIRS = {
    "india": REPO_ROOT / "data" / "extracted" / "India" / "train",
    "japan": REPO_ROOT / "data" / "extracted" / "Japan" / "train",
}

YOLO_DIR = REPO_ROOT / "data" / "yolo"
SPLITS_DIR = REPO_ROOT / "configs" / "splits"
DATASETS_DIR = REPO_ROOT / "configs" / "datasets"
SANITY_DIR = REPO_ROOT / "outputs" / "sanity_check_boxes"
SUMMARY_PATH = REPO_ROOT / "outputs" / "split_summary.md"

# Only keep these 4 target classes; ignore D01, D0w0, D11, D43, D44, D50, etc.
TARGET_CLASSES = {
    "D00": 0,  # longitudinal crack
    "D10": 1,  # transverse crack (rare in India!)
    "D20": 2,  # alligator crack
    "D40": 3,  # pothole
}
CLASS_NAMES = {v: k for k, v in TARGET_CLASSES.items()}

# Priority for group-aware stratification (rarest class first)
STRAT_PRIORITY = [1, 0, 2, 3]  # D10 > D00 > D20 > D40 > background (-1)

# Colors for visual sanity checks (RGB)
BOX_COLORS = {
    0: (0, 255, 0),    # D00: green
    1: (255, 0, 0),    # D10: red
    2: (255, 165, 0),  # D20: orange
    3: (0, 128, 255),  # D40: blue
}

DHASH_MAX_DIST = 4
PRIMARY_SEED = 42
SUBSET_SEEDS = {
    42: [100, 500, 1000],
    101: [100, 500],
    202: [100, 500],
}


# ---------------------------------------------------------------------------
# Helpers: File Linking & XML -> YOLO Conversion
# ---------------------------------------------------------------------------
def link_or_copy(src: Path, dst: Path) -> None:
    """Link src -> dst using symlink, falling back to hardlink or copy."""
    if dst.exists() or dst.is_symlink():
        return
    try:
        os.symlink(src.resolve(), dst)
    except OSError:
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)


def parse_voc_to_yolo(xml_path: Path, img_path: Path) -> tuple[list[tuple[int, float, float, float, float]], int]:
    """
    Parse one Pascal VOC XML file and convert target-class boxes to YOLO format.
    Returns (list_of_boxes, skipped_invalid_count).
    Each box is (class_id, x_center, y_center, width, height) normalized to [0, 1].
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    # Get image dimensions from XML (fallback to reading image header if missing)
    size_el = root.find("size")
    if size_el is not None:
        img_w = float(size_el.find("width").text)
        img_h = float(size_el.find("height").text)
    else:
        with Image.open(img_path) as im:
            img_w, img_h = float(im.width), float(im.height)

    if img_w <= 0 or img_h <= 0:
        with Image.open(img_path) as im:
            img_w, img_h = float(im.width), float(im.height)

    boxes = []
    skipped = 0

    for obj in root.findall("object"):
        name_el = obj.find("name")
        if name_el is None or not name_el.text:
            continue
        cls_name = name_el.text.strip()
        if cls_name not in TARGET_CLASSES:
            continue

        bnd = obj.find("bndbox")
        if bnd is None:
            skipped += 1
            continue

        xmin = float(bnd.find("xmin").text)
        ymin = float(bnd.find("ymin").text)
        xmax = float(bnd.find("xmax").text)
        ymax = float(bnd.find("ymax").text)

        # Ensure proper ordering and clamp to image bounds [0, img_w] / [0, img_h]
        xmin = max(0.0, min(xmin, img_w))
        xmax = max(0.0, min(xmax, img_w))
        ymin = max(0.0, min(ymin, img_h))
        ymax = max(0.0, min(ymax, img_h))

        if xmax <= xmin or ymax <= ymin:
            skipped += 1
            continue

        x_center = ((xmin + xmax) / 2.0) / img_w
        y_center = ((ymin + ymax) / 2.0) / img_h
        w = (xmax - xmin) / img_w
        h = (ymax - ymin) / img_h

        # Clamp normalized values to [0, 1]
        x_center = max(0.0, min(1.0, x_center))
        y_center = max(0.0, min(1.0, y_center))
        w = max(0.0, min(1.0, w))
        h = max(0.0, min(1.0, h))

        if w <= 0.0 or h <= 0.0:
            skipped += 1
            continue

        boxes.append((TARGET_CLASSES[cls_name], x_center, y_center, w, h))

    return boxes, skipped


def convert_country(country: str, sample_limit: int | None = None) -> tuple[list[dict], int]:
    """
    Convert all (or `sample_limit`) labelled training images for one country.
    Returns (records, total_skipped_boxes).
    """
    raw_dir = RAW_TRAIN_DIRS[country]
    xml_dir = raw_dir / "annotations" / "xmls"
    img_dir = raw_dir / "images"

    out_img_dir = YOLO_DIR / country / "images"
    out_lbl_dir = YOLO_DIR / country / "labels"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    xml_files = sorted(xml_dir.glob("*.xml"))
    if sample_limit is not None:
        xml_files = xml_files[:sample_limit]

    print(f"[{country}] Converting {len(xml_files):,} labelled images...")

    records = []
    total_skipped = 0

    for idx, xml_path in enumerate(xml_files, 1):
        stem = xml_path.stem
        img_path = img_dir / f"{stem}.jpg"
        if not img_path.exists():
            # Fallback in case of .png or .jpeg
            matches = list(img_dir.glob(f"{stem}.*"))
            if not matches:
                continue
            img_path = matches[0]

        boxes, skipped = parse_voc_to_yolo(xml_path, img_path)
        total_skipped += skipped

        # Link image into data/yolo/<country>/images/
        dst_img = out_img_dir / img_path.name
        link_or_copy(img_path, dst_img)

        # Write YOLO .txt label file (empty if 0 target-class objects)
        dst_lbl = out_lbl_dir / f"{stem}.txt"
        lines = [f"{cls_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}" for cls_id, xc, yc, w, h in boxes]
        dst_lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

        rel_img_path = f"data/yolo/{country}/images/{img_path.name}"
        class_counts = Counter(b[0] for b in boxes)

        records.append({
            "stem": stem,
            "rel_path": rel_img_path,
            "img_path": img_path,
            "yolo_img_path": dst_img,
            "yolo_lbl_path": dst_lbl,
            "class_counts": class_counts,
            "n_boxes": len(boxes),
        })

        if idx % 2000 == 0 or idx == len(xml_files):
            print(f"  ... {idx:,}/{len(xml_files):,} done")

    print(f"[{country}] Finished. Skipped invalid/zero-area boxes: {total_skipped}")
    return records, total_skipped


# ---------------------------------------------------------------------------
# Helpers: Near-Duplicate Grouping (dHash + Union-Find)
# ---------------------------------------------------------------------------
class UnionFind:
    """Simple Disjoint Set Union (Union-Find) for clustering near-duplicates."""

    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def group_near_duplicates(records: list[dict], country: str, max_dist: int = DHASH_MAX_DIST) -> dict[int, list[dict]]:
    """
    Compute 64-bit dHash for every image and group near-duplicates (Hamming <= max_dist)
    using 4-band pigeonhole bucketing (fast exact check, same logic as inspect_data.py).
    """
    print(f"[{country}] Computing dHash for {len(records):,} images...")
    dhashes: list[int] = []
    for idx, rec in enumerate(records, 1):
        with Image.open(rec["img_path"]) as im:
            h = int(str(imagehash.dhash(im)), 16)
        dhashes.append(h)
        if idx % 2000 == 0 or idx == len(records):
            print(f"  ... hashed {idx:,}/{len(records):,}")

    # Pigeonhole principle: if 64-bit hashes differ by <= 4 bits across 5 bands,
    # at least one band must match identically.
    n = len(dhashes)
    uf = UnionFind(n)
    band_masks = [
        (0, 0x1FFF),       # 13 bits
        (13, 0x1FFF),      # 13 bits
        (26, 0x1FFF),      # 13 bits
        (39, 0x1FFF),      # 13 bits
        (52, 0xFFF),       # 12 bits
    ]
    buckets: dict[tuple[int, int], list[int]] = defaultdict(list)

    for i, h in enumerate(dhashes):
        candidates = set()
        for band_id, (shift, mask) in enumerate(band_masks):
            key = (band_id, (h >> shift) & mask)
            for j in buckets[key]:
                candidates.add(j)
            buckets[key].append(i)
        for j in candidates:
            if (h ^ dhashes[j]).bit_count() <= max_dist:
                uf.union(i, j)

    groups: dict[int, list[dict]] = defaultdict(list)
    for i, rec in enumerate(records):
        gid = uf.find(i)
        rec["group_id"] = gid
        groups[gid].append(rec)

    multi_groups = sum(1 for g in groups.values() if len(g) > 1)
    multi_images = sum(len(g) for g in groups.values() if len(g) > 1)
    print(f"[{country}] Found {len(groups):,} total groups ({multi_groups:,} near-dup groups covering {multi_images:,} images).")
    return groups


def get_group_strat_label(group_recs: list[dict]) -> int:
    """Return the rarest target class present in the group, or -1 for background."""
    present = set()
    for rec in group_recs:
        present.update(rec["class_counts"].keys())
    for cls_id in STRAT_PRIORITY:
        if cls_id in present:
            return cls_id
    return -1


def stratified_group_split(
    groups: dict[int, list[dict]],
    ratios: dict[str, float],
    seed: int,
) -> dict[str, list[dict]]:
    """
    Split groups into named splits matching `ratios`, stratified by rarest class per group.
    Guarantees every near-duplicate group stays completely inside ONE split.
    """
    rng = random.Random(seed)
    by_label: dict[int, list[list[dict]]] = defaultdict(list)
    for g_recs in groups.values():
        label = get_group_strat_label(g_recs)
        by_label[label].append(g_recs)

    split_names = list(ratios.keys())
    splits: dict[str, list[dict]] = {name: [] for name in split_names}

    for label in sorted(by_label.keys()):
        label_groups = by_label[label]
        rng.shuffle(label_groups)

        # Target number of images per split for this stratum
        total_imgs = sum(len(g) for g in label_groups)
        targets = {name: total_imgs * ratios[name] for name in split_names}
        assigned = {name: 0 for name in split_names}

        for g_recs in label_groups:
            # Assign group to the split that is furthest behind its target ratio
            best_split = max(split_names, key=lambda name: targets[name] - assigned[name])
            splits[best_split].extend(g_recs)
            assigned[best_split] += len(g_recs)

    # Sort deterministically by relative path
    for name in split_names:
        splits[name].sort(key=lambda r: r["rel_path"])

    return splits


# ---------------------------------------------------------------------------
# Helpers: Nested Subsets, Writing Manifests/YAMLs, Verification & Summary
# ---------------------------------------------------------------------------
def build_nested_subsets(train_pool: list[dict], sizes: list[int], seed: int) -> dict[int, list[dict]]:
    """
    Draw strictly nested subsets from `train_pool` (natural background rate).
    Example: sizes=[100, 500, 1000] -> 100 ⊂ 500 ⊂ 1000 ⊂ train_pool.
    """
    rng = random.Random(seed)
    shuffled = list(train_pool)
    rng.shuffle(shuffled)

    subsets = {}
    for size in sorted(sizes):
        assert size <= len(shuffled), f"Requested subset size {size} > train_pool size {len(shuffled)}"
        sub = sorted(shuffled[:size], key=lambda r: r["rel_path"])
        subsets[size] = sub
    return subsets


def write_manifest(path: Path, records: list[dict]) -> None:
    """Write relative image paths, one per line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(r["rel_path"] for r in records) + "\n", encoding="utf-8")


def write_dataset_yaml(path: Path, train_manifest: str, val_manifest: str, test_manifest: str) -> None:
    """Write an Ultralytics dataset YAML config using repo-root-relative paths."""
    path.parent.mkdir(parents=True, exist_ok=True)
    content = (
        f"path: .\n"
        f"train: {train_manifest}\n"
        f"val: {val_manifest}\n"
        f"test: {test_manifest}\n"
        f"\n"
        f"names:\n"
        f"  0: D00\n"
        f"  1: D10\n"
        f"  2: D20\n"
        f"  3: D40\n"
    )
    path.write_text(content, encoding="utf-8")


def verify_yolo_labels(records: list[dict], country: str) -> None:
    """Assert every box in every converted YOLO .txt file is strictly within [0, 1] with w, h > 0."""
    for rec in records:
        text = rec["yolo_lbl_path"].read_text(encoding="utf-8").strip()
        if not text:
            continue
        for line_no, line in enumerate(text.splitlines(), 1):
            parts = line.split()
            assert len(parts) == 5, f"[{country}] Bad format in {rec['yolo_lbl_path']}:{line_no}: {line}"
            cls_id = int(parts[0])
            xc, yc, w, h = map(float, parts[1:])
            assert cls_id in CLASS_NAMES, f"Invalid class_id {cls_id}"
            assert 0.0 <= xc <= 1.0, f"xc out of [0,1]: {xc}"
            assert 0.0 <= yc <= 1.0, f"yc out of [0,1]: {yc}"
            assert 0.0 < w <= 1.0, f"w invalid: {w}"
            assert 0.0 < h <= 1.0, f"h invalid: {h}"


def render_sanity_checks(india_recs: list[dict], japan_recs: list[dict], n_per_country: int = 5) -> None:
    """
    Draw bounding boxes FROM THE CONVERTED YOLO .txt FILES (not XMLs) onto damaged images
    and save them under outputs/sanity_check_boxes/ for visual inspection.
    """
    SANITY_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(PRIMARY_SEED)

    for country, recs in [("india", india_recs), ("japan", japan_recs)]:
        damaged = [r for r in recs if r["n_boxes"] > 0]
        chosen = rng.sample(damaged, min(n_per_country, len(damaged)))

        for rec in chosen:
            with Image.open(rec["yolo_img_path"]) as im:
                im = im.convert("RGB")
                draw = ImageDraw.Draw(im)
                img_w, img_h = im.size

                # Read directly from the converted YOLO .txt label file
                text = rec["yolo_lbl_path"].read_text(encoding="utf-8").strip()
                for line in text.splitlines():
                    cls_id, xc, yc, w, h = line.split()
                    cls_id = int(cls_id)
                    xc, yc, w, h = float(xc), float(yc), float(w), float(h)

                    x1 = (xc - w / 2.0) * img_w
                    y1 = (yc - h / 2.0) * img_h
                    x2 = (xc + w / 2.0) * img_w
                    y2 = (yc + h / 2.0) * img_h

                    color = BOX_COLORS.get(cls_id, (255, 255, 0))
                    draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
                    draw.text((x1 + 3, max(0, y1 - 12)), CLASS_NAMES[cls_id], fill=color)

                out_path = SANITY_DIR / f"{country}_{rec['stem']}_boxes.jpg"
                im.save(out_path, quality=92)

    print(f"Saved visual sanity check images to {SANITY_DIR.relative_to(REPO_ROOT)}/")


def summarize_split(name: str, records: list[dict]) -> dict:
    """Compute image count, background %, and per-class instance counts for one split."""
    total_imgs = len(records)
    bg_imgs = sum(1 for r in records if r["n_boxes"] == 0)
    bg_pct = (100.0 * bg_imgs / total_imgs) if total_imgs else 0.0
    cls_totals = Counter()
    for r in records:
        cls_totals.update(r["class_counts"])
    return {
        "name": name,
        "images": total_imgs,
        "bg_pct": bg_pct,
        "D00": cls_totals[0],
        "D10": cls_totals[1],
        "D20": cls_totals[2],
        "D40": cls_totals[3],
        "total_boxes": sum(cls_totals.values()),
    }


def write_summary_md(stats_rows: list[dict], skipped_india: int, skipped_japan: int) -> None:
    """Write outputs/split_summary.md with a clean Markdown table."""
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# RoadML Split Summary (Phase b)",
        "",
        "All splits are leakage-free (dHash Hamming <= 4 clusters kept intact within one split).",
        "All India subsets are strictly nested and drawn only from `india_train_full`.",
        "",
        f"- Skipped invalid/zero-area boxes — **India:** {skipped_india} | **Japan:** {skipped_japan}",
        "",
        "| Split / Subset | Images | Background % | D00 | D10 | D20 | D40 | Total Boxes |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in stats_rows:
        lines.append(
            f"| `{row['name']}` | {row['images']:,} | {row['bg_pct']:.1f}% | "
            f"{row['D00']:,} | {row['D10']:,} | {row['D20']:,} | {row['D40']:,} | {row['total_boxes']:,} |"
        )
    lines.append("")
    SUMMARY_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved split summary to {SUMMARY_PATH.relative_to(REPO_ROOT)}")


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Convert Pascal VOC XMLs to YOLO and build leakage-free splits.")
    parser.add_argument("--sample", type=int, default=None, help="Test conversion on N images per country and stop.")
    parser.add_argument(
        "--prepare-only",
        "--from-manifests",
        dest="prepare_only",
        action="store_true",
        help="Convert data/extracted/ into data/yolo/ only, reusing committed configs/splits/ manifests.",
    )
    args = parser.parse_args()

    # Mode 1: Small sample test
    if args.sample is not None:
        print(f"=== SAMPLE MODE (--sample {args.sample}) ===")
        india_recs, inv_i = convert_country("india", sample_limit=args.sample)
        japan_recs, inv_j = convert_country("japan", sample_limit=args.sample)
        verify_yolo_labels(india_recs, "india")
        verify_yolo_labels(japan_recs, "japan")
        print(f"Sample check PASSED! India: {len(india_recs)} imgs (skipped {inv_i}), Japan: {len(japan_recs)} imgs (skipped {inv_j}).")
        return

    # Convert full labelled training sets (ignoring official unlabelled test/ folders)
    india_recs, skipped_india = convert_country("india")
    japan_recs, skipped_japan = convert_country("japan")
    verify_yolo_labels(india_recs, "india")
    verify_yolo_labels(japan_recs, "japan")

    # Mode 2: Kaggle prepare-only (reuse committed manifests)
    if args.prepare_only:
        print("=== PREPARE-ONLY MODE: Reusing existing configs/splits/ manifests. ===")
        return

    # Leakage-free near-duplicate grouping
    india_groups = group_near_duplicates(india_recs, "india", max_dist=DHASH_MAX_DIST)
    japan_groups = group_near_duplicates(japan_recs, "japan", max_dist=DHASH_MAX_DIST)

    # Split India (~70% train_pool / ~10% val / ~20% locked test)
    india_splits = stratified_group_split(
        india_groups,
        ratios={"train_pool": 0.70, "val": 0.10, "test": 0.20},
        seed=PRIMARY_SEED,
    )

    # Split Japan (90% train / 10% val)
    japan_splits = stratified_group_split(
        japan_groups,
        ratios={"train": 0.90, "val": 0.10},
        seed=PRIMARY_SEED,
    )

    # Assert ZERO image overlap & ZERO group overlap
    def assert_disjoint(splits_dict: dict[str, list[dict]], label: str) -> None:
        names = list(splits_dict.keys())
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = splits_dict[names[i]], splits_dict[names[j]]
                img_overlap = {r["rel_path"] for r in a} & {r["rel_path"] for r in b}
                grp_overlap = {r["group_id"] for r in a} & {r["group_id"] for r in b}
                assert not img_overlap, f"[{label}] Image overlap between {names[i]} and {names[j]}: {len(img_overlap)}"
                assert not grp_overlap, f"[{label}] Group overlap between {names[i]} and {names[j]}: {len(grp_overlap)}"
        print(f"[{label}] Verified ZERO image overlap and ZERO near-duplicate group overlap.")

    assert_disjoint(india_splits, "india")
    assert_disjoint(japan_splits, "japan")

    # Save base manifests
    india_pool = india_splits["train_pool"]
    write_manifest(SPLITS_DIR / "india_train_full.txt", india_pool)
    write_manifest(SPLITS_DIR / "india_val.txt", india_splits["val"])
    write_manifest(SPLITS_DIR / "india_test.txt", india_splits["test"])
    write_manifest(SPLITS_DIR / "japan_train.txt", japan_splits["train"])
    write_manifest(SPLITS_DIR / "japan_val.txt", japan_splits["val"])

    # Save base dataset YAMLs
    write_dataset_yaml(
        DATASETS_DIR / "japan.yaml",
        train_manifest="configs/splits/japan_train.txt",
        val_manifest="configs/splits/japan_val.txt",
        test_manifest="configs/splits/india_test.txt",
    )
    write_dataset_yaml(
        DATASETS_DIR / "india_full.yaml",
        train_manifest="configs/splits/india_train_full.txt",
        val_manifest="configs/splits/india_val.txt",
        test_manifest="configs/splits/india_test.txt",
    )

    stats_rows = [
        summarize_split("japan_train", japan_splits["train"]),
        summarize_split("japan_val", japan_splits["val"]),
        summarize_split("india_train_full", india_pool),
        summarize_split("india_val", india_splits["val"]),
        summarize_split("india_test", india_splits["test"]),
    ]

    # Build nested India subsets and assert strict nesting
    pool_set = {r["rel_path"] for r in india_pool}
    for seed, sizes in SUBSET_SEEDS.items():
        subsets = build_nested_subsets(india_pool, sizes, seed=seed)
        prev_set: set[str] = set()
        for size in sorted(sizes):
            cur_recs = subsets[size]
            cur_set = {r["rel_path"] for r in cur_recs}
            if prev_set:
                assert prev_set < cur_set, f"Nesting failed for s{seed} at size {size}"
            assert cur_set < pool_set, f"Subset {size} (s{seed}) not strictly inside train_pool"
            prev_set = cur_set

            split_name = f"india_{size}_s{seed}"
            write_manifest(SPLITS_DIR / f"{split_name}.txt", cur_recs)
            write_dataset_yaml(
                DATASETS_DIR / f"{split_name}.yaml",
                train_manifest=f"configs/splits/{split_name}.txt",
                val_manifest="configs/splits/india_val.txt",
                test_manifest="configs/splits/india_test.txt",
            )
            stats_rows.append(summarize_split(split_name, cur_recs))

    print("Verified strict nesting for all India subsets (s42, s101, s202).")

    # Render visual sanity check images (boxes drawn FROM converted YOLO .txt files)
    render_sanity_checks(india_recs, japan_recs, n_per_country=5)

    # Write Markdown summary
    write_summary_md(stats_rows, skipped_india, skipped_japan)
    print("Phase (b) complete!")


if __name__ == "__main__":
    main()
