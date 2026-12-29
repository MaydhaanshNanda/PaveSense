"""Inspect the extracted RDD2022 India and Japan datasets.

This script checks folder structure, image/annotation counts, Pascal VOC XML
validity, class distributions, background (zero-label) images, top resolutions,
and duplicate / near-duplicate images inside India's training set.

Usage:
    python scripts/inspect_data.py --sample 10   # Test on 10 images per country
    python scripts/inspect_data.py               # Full dataset report
"""

import argparse
from collections import Counter, defaultdict
import hashlib
from pathlib import Path
import xml.etree.ElementTree as ET

import imagehash
from PIL import Image, UnidentifiedImageError

# Target classes for this research project (all other labels are reported separately)
TARGET_CLASSES = ["D00", "D10", "D20", "D40"]
TARGET_CLASS_SET = set(TARGET_CLASSES)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

REPO_ROOT = Path(__file__).resolve().parent.parent
EXTRACTED_DIR = REPO_ROOT / "data" / "extracted"
REPORT_PATH = REPO_ROOT / "outputs" / "data_inspection_report.md"


def find_country_root(country: str) -> Path:
    """Locate the extracted folder for a country (handles optional wrapper dir)."""
    direct = EXTRACTED_DIR / country
    if direct.exists():
        return direct
    for candidate in EXTRACTED_DIR.rglob(country):
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(
        f"Could not find extracted folder for '{country}' under {EXTRACTED_DIR}"
    )


def summarize_folder_tree(root: Path, max_depth: int = 3) -> list[str]:
    """Return simple Markdown lines showing the directory tree and file counts."""
    lines = [f"{root.name}/"]

    def walk(current: Path, depth: int, prefix: str) -> None:
        if depth > max_depth:
            return
        subdirs = sorted([p for p in current.iterdir() if p.is_dir()])
        files = [p for p in current.iterdir() if p.is_file()]
        if files and not subdirs:
            lines.append(f"{prefix}└── ({len(files)} files)")
            return
        for idx, subdir in enumerate(subdirs):
            is_last = idx == len(subdirs) - 1
            connector = "└── " if is_last else "├── "
            direct_files = sum(1 for p in subdir.iterdir() if p.is_file())
            suffix = f" ({direct_files} files)" if direct_files else ""
            lines.append(f"{prefix}{connector}{subdir.name}/{suffix}")
            next_prefix = prefix + ("    " if is_last else "│   ")
            walk(subdir, depth + 1, next_prefix)

    walk(root, 1, "")
    return lines


def list_images(folder: Path) -> list[Path]:
    """List all image files directly inside folder, sorted by filename."""
    if not folder.exists():
        return []
    return sorted(
        p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def parse_voc_xml(xml_path: Path) -> tuple[bool, list[str], dict]:
    """Parse a Pascal VOC XML file and return (is_voc, class_names, example_info)."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    is_voc = root.tag == "annotation"

    labels = []
    first_box = None
    for obj in root.findall("object"):
        name_el = obj.find("name")
        if name_el is not None and name_el.text:
            label = name_el.text.strip()
            labels.append(label)
            if first_box is None:
                bnd = obj.find("bndbox")
                if bnd is not None:
                    first_box = {
                        "label": label,
                        "xmin": bnd.findtext("xmin"),
                        "ymin": bnd.findtext("ymin"),
                        "xmax": bnd.findtext("xmax"),
                        "ymax": bnd.findtext("ymax"),
                    }

    size_el = root.find("size")
    size_info = {
        "width": size_el.findtext("width") if size_el is not None else None,
        "height": size_el.findtext("height") if size_el is not None else None,
    }
    return is_voc, labels, {"file": xml_path.name, "size": size_info, "first_box": first_box}


def md5_of_file(path: Path) -> str:
    """Compute the MD5 hash of a file for exact duplicate detection."""
    hasher = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


class UnionFind:
    """Simple Union-Find structure to group duplicate / near-duplicate images."""

    def __init__(self, n: int) -> None:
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


def count_near_duplicate_groups(dhash_ints: list[int], max_dist: int = 4) -> tuple[int, int]:
    """Group images whose 64-bit dHash Hamming distance is <= max_dist.

    Returns (num_groups_with_2_plus_images, total_images_in_those_groups).
    """
    n = len(dhash_ints)
    if n == 0:
        return 0, 0

    uf = UnionFind(n)
    # Using XOR + int.bit_count() in Python 3.12 is very fast for ~7k hashes.
    # For a quick pre-filter, we still check exact Hamming distance on unique hashes.
    hash_to_indices: dict[int, list[int]] = defaultdict(list)
    for idx, h in enumerate(dhash_ints):
        hash_to_indices[h].append(idx)

    # First union exact same dHash values
    unique_hashes = list(hash_to_indices.keys())
    for indices in hash_to_indices.values():
        for j in range(1, len(indices)):
            uf.union(indices[0], indices[j])

    # Then compare unique dHashes pairwise
    m = len(unique_hashes)
    for i in range(m):
        hi = unique_hashes[i]
        rep_i = hash_to_indices[hi][0]
        for j in range(i + 1, m):
            hj = unique_hashes[j]
            if (hi ^ hj).bit_count() <= max_dist:
                uf.union(rep_i, hash_to_indices[hj][0])

    groups: dict[int, int] = defaultdict(int)
    for idx in range(n):
        groups[uf.find(idx)] += 1

    dup_groups = [count for count in groups.values() if count >= 2]
    return len(dup_groups), sum(dup_groups)


def inspect_country(country: str, sample_limit: int | None = None, check_dups: bool = False) -> dict:
    """Inspect one country's extracted RDD2022 folder."""
    root = find_country_root(country)
    train_images_dir = root / "train" / "images"
    train_xml_dir = root / "train" / "annotations" / "xmls"
    test_images_dir = root / "test" / "images"

    all_train_images = list_images(train_images_dir)
    all_test_images = list_images(test_images_dir)

    images_to_scan = all_train_images[:sample_limit] if sample_limit else all_train_images

    target_counts = Counter()
    other_counts = Counter()
    resolutions = Counter()

    voc_confirmed = 0
    missing_xml = 0
    corrupt_xml = 0
    corrupt_images = 0
    background_images = 0
    examples = []

    md5_groups: dict[str, list[str]] = defaultdict(list)
    dhash_ints: list[int] = []

    for img_path in images_to_scan:
        # Read image size (and hashes if requested for India)
        try:
            with Image.open(img_path) as img:
                resolutions[f"{img.width}x{img.height}"] += 1
                if check_dups:
                    dhash_ints.append(int(str(imagehash.dhash(img)), 16))
        except (UnidentifiedImageError, OSError):
            corrupt_images += 1

        if check_dups:
            md5_groups[md5_of_file(img_path)].append(img_path.name)

        # Look up matching Pascal VOC XML annotation
        xml_path = train_xml_dir / f"{img_path.stem}.xml"
        if not xml_path.exists():
            missing_xml += 1
            background_images += 1
            continue

        try:
            is_voc, labels, example = parse_voc_xml(xml_path)
            if is_voc:
                voc_confirmed += 1
            if len(examples) < 3:
                examples.append(example)
        except ET.ParseError:
            corrupt_xml += 1
            continue

        has_target = False
        for label in labels:
            if label in TARGET_CLASS_SET:
                target_counts[label] += 1
                has_target = True
            else:
                other_counts[label] += 1

        if not has_target:
            background_images += 1

    # Also check for orphan XML files (XMLs without a matching image) in full mode
    orphan_xml = 0
    if not sample_limit and train_xml_dir.exists():
        img_stems = {p.stem for p in all_train_images}
        xml_files = [p for p in train_xml_dir.iterdir() if p.suffix.lower() == ".xml"]
        orphan_xml = sum(1 for x in xml_files if x.stem not in img_stems)

    result = {
        "country": country,
        "root": root,
        "tree": summarize_folder_tree(root),
        "total_train_images": len(all_train_images),
        "scanned_images": len(images_to_scan),
        "total_test_images": len(all_test_images),
        "voc_confirmed": voc_confirmed,
        "missing_xml": missing_xml,
        "corrupt_xml": corrupt_xml,
        "corrupt_images": corrupt_images,
        "orphan_xml": orphan_xml,
        "target_counts": target_counts,
        "other_counts": other_counts,
        "background_images": background_images,
        "top_resolutions": resolutions.most_common(5),
        "examples": examples,
    }

    if check_dups:
        exact_dup_groups = [names for names in md5_groups.values() if len(names) >= 2]
        result["md5_dup_groups"] = len(exact_dup_groups)
        result["md5_dup_images"] = sum(len(g) for g in exact_dup_groups)
        near_groups, near_images = count_near_duplicate_groups(dhash_ints, max_dist=4)
        result["dhash_dup_groups"] = near_groups
        result["dhash_dup_images"] = near_images

    return result


def build_markdown_report(india: dict, japan: dict) -> str:
    """Format the full inspection results as a clean Markdown report."""
    lines = [
        "# RDD2022 Data Inspection Report",
        "",
        "Automated summary of the extracted `India` and `Japan` datasets (unlabelled official `test/` folders are counted for reference and excluded from all training stats).",
        "",
        "## (a) Folder Structure",
        "",
        "### India",
        "```text",
        *india["tree"],
        "```",
        "",
        "### Japan",
        "```text",
        *japan["tree"],
        "```",
        "",
        "## (b) Total Labelled Training vs. Unlabelled Test Images",
        "",
        "| Country | Labelled Train Images | Official Unlabelled Test Images |",
        "| --- | ---: | ---: |",
        f"| India | {india['total_train_images']:,} | {india['total_test_images']:,} |",
        f"| Japan | {japan['total_train_images']:,} | {japan['total_test_images']:,} |",
        "",
        "## (c) Annotation Format & File Integrity",
        "",
        "Annotations are verified to use **Pascal VOC XML** (`<annotation>` root tag).",
        "",
        "| Country | Valid VOC XMLs | Missing XMLs | Corrupt XMLs | Corrupt Images | Orphan XMLs |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        f"| India | {india['voc_confirmed']:,} | {india['missing_xml']:,} | {india['corrupt_xml']:,} | {india['corrupt_images']:,} | {india['orphan_xml']:,} |",
        f"| Japan | {japan['voc_confirmed']:,} | {japan['missing_xml']:,} | {japan['corrupt_xml']:,} | {japan['corrupt_images']:,} | {japan['orphan_xml']:,} |",
        "",
        "## (d) Class Instance Counts",
        "",
        "### Target Classes",
        "",
        "| Class | Description | India | Japan |",
        "| --- | --- | ---: | ---: |",
        f"| D00 | Longitudinal crack | {india['target_counts']['D00']:,} | {japan['target_counts']['D00']:,} |",
        f"| D10 | Transverse crack | {india['target_counts']['D10']:,} | {japan['target_counts']['D10']:,} |",
        f"| D20 | Alligator crack | {india['target_counts']['D20']:,} | {japan['target_counts']['D20']:,} |",
        f"| D40 | Pothole | {india['target_counts']['D40']:,} | {japan['target_counts']['D40']:,} |",
        "",
        "### Other Labels Found (Ignored in Target Classes)",
        "",
    ]

    all_other = sorted(set(india["other_counts"].keys()) | set(japan["other_counts"].keys()))
    if all_other:
        lines.append("| Label | India | Japan |")
        lines.append("| --- | ---: | ---: |")
        for label in all_other:
            lines.append(
                f"| {label} | {india['other_counts'][label]:,} | {japan['other_counts'][label]:,} |"
            )
    else:
        lines.append("None found.")

    ind_bg_pct = (
        100.0 * india["background_images"] / india["scanned_images"]
        if india["scanned_images"]
        else 0.0
    )
    jpn_bg_pct = (
        100.0 * japan["background_images"] / japan["scanned_images"]
        if japan["scanned_images"]
        else 0.0
    )

    lines.extend([
        "",
        "## (e) Zero Target-Class Images (Background / No-Damage)",
        "",
        "| Country | Background Images | Total Train Images | Percentage |",
        "| --- | ---: | ---: | ---: |",
        f"| India | {india['background_images']:,} | {india['scanned_images']:,} | {ind_bg_pct:.2f}% |",
        f"| Japan | {japan['background_images']:,} | {japan['scanned_images']:,} | {jpn_bg_pct:.2f}% |",
        "",
        "## (f) Top 5 Image Resolutions (`width x height`)",
        "",
        "### India",
        "| Resolution | Count |",
        "| --- | ---: |",
    ])
    for res, count in india["top_resolutions"]:
        lines.append(f"| {res} | {count:,} |")

    lines.extend([
        "",
        "### Japan",
        "| Resolution | Count |",
        "| --- | ---: |",
    ])
    for res, count in japan["top_resolutions"]:
        lines.append(f"| {res} | {count:,} |")

    lines.extend([
        "",
        "## (g) Duplicate Check (India Training Set)",
        "",
        "| Check | Duplicate Groups (2+ images) | Total Images in Groups |",
        "| --- | ---: | ---: |",
        f"| Exact duplicates (MD5) | {india.get('md5_dup_groups', 0):,} | {india.get('md5_dup_images', 0):,} |",
        f"| Near-duplicates (dHash, Hamming ≤ 4) | {india.get('dhash_dup_groups', 0):,} | {india.get('dhash_dup_images', 0):,} |",
        "",
    ])

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect RDD2022 India and Japan datasets.")
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="Run a quick test on the first N training images per country.",
    )
    args = parser.parse_args()

    if args.sample:
        print(f"=== SAMPLE MODE ({args.sample} images per country) ===")
        for country in ["India", "Japan"]:
            res = inspect_country(country, sample_limit=args.sample, check_dups=(country == "India"))
            print(f"\n--- {country} ---")
            print(f"Scanned: {res['scanned_images']} / {res['total_train_images']} train images "
                  f"({res['total_test_images']} test images ignored)")
            print(f"Valid VOC XMLs: {res['voc_confirmed']} | Missing: {res['missing_xml']} | Corrupt: {res['corrupt_xml']}")
            print(f"Target counts: {dict(res['target_counts'])}")
            print(f"Other labels : {dict(res['other_counts'])}")
            print(f"Background   : {res['background_images']}")
            print(f"Top res      : {res['top_resolutions']}")
            print("Example parsed XMLs:")
            for ex in res["examples"]:
                print(f"  {ex}")
        return

    print("Inspecting India (with MD5 + dHash duplicate check)...")
    india = inspect_country("India", check_dups=True)
    print("Inspecting Japan...")
    japan = inspect_country("Japan", check_dups=False)

    report = build_markdown_report(india, japan)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")

    print(f"\nSaved report to {REPORT_PATH}\n")
    print(report)


if __name__ == "__main__":
    main()
