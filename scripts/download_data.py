"""Download and extract RDD2022 India and Japan datasets from Figshare.

Queries the official Figshare API (article 21431547) for the download URL of
RDD2022_released_through_CRDDC2022.zip, then uses `remotezip` to inspect the
archive and extract ONLY the India and Japan folders into data/extracted/
(avoiding downloading the full 12.35 GB archive).

If `remotezip` / HTTP range requests fail on Figshare's CDN, the script falls
back to streaming-downloading the zip into data/raw/ with resume support and
extracting only India and Japan.

Usage:
    python scripts/download_data.py --dry-run   # Check API URL and paths only
    python scripts/download_data.py             # Extract India and Japan only
"""

import argparse
from pathlib import Path
import sys
import zipfile

from remotezip import RemoteZip, RemoteIOError
import requests
from tqdm import tqdm

# Official Figshare API endpoint for RDD2022 (DOI: 10.6084/m9.figshare.21431547)
FIGSHARE_API_URL = "https://api.figshare.com/v2/articles/21431547"
ARCHIVE_NAME = "RDD2022_released_through_CRDDC2022.zip"

# Only extract these countries for our research project
TARGET_COUNTRIES = ["India", "Japan"]

# Project folders (relative to repo root)
REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "data" / "raw"
EXTRACTED_DIR = REPO_ROOT / "data" / "extracted"

# Chunk size for streaming fallback download (1 MB)
CHUNK_SIZE = 1024 * 1024


def format_bytes(num_bytes: int | None) -> str:
    """Convert a byte count into a human-readable string like '1.23 GB'."""
    if num_bytes is None:
        return "unknown size"
    value = float(num_bytes)
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if value < 1024 or unit == "TB":
            return f"{value:.2f} {unit}"
        value /= 1024
    return f"{num_bytes} B"


def get_figshare_file_info() -> tuple[str, int | None]:
    """Query the public Figshare API for the RDD2022 zip download URL and size."""
    resp = requests.get(FIGSHARE_API_URL, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    for file_info in data.get("files", []):
        if file_info.get("name") == ARCHIVE_NAME:
            return file_info["download_url"], file_info.get("size")

    raise RuntimeError(f"Could not find '{ARCHIVE_NAME}' in Figshare article 21431547.")


def match_target_country(member_name: str, countries: list[str]) -> str | None:
    """Return the country name if a zip entry belongs to one of the target countries.

    Handles both folder layouts (e.g. 'RDD2022/India/...') and nested country
    archives (e.g. 'RDD2022/India.zip').
    """
    p = Path(member_name)
    for country in countries:
        if country in p.parts or p.name.lower() == f"{country.lower()}.zip":
            return country
    return None


def extract_selected_members(zf: zipfile.ZipFile | RemoteZip, members: list[zipfile.ZipInfo]) -> None:
    """Extract only the specified ZipInfo members into data/extracted/.

    If a member is a nested country zip (e.g. 'RDD2022/India.zip'), save it to
    data/raw/ and unpack it into data/extracted/.
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    EXTRACTED_DIR.mkdir(parents=True, exist_ok=True)
    for info in tqdm(members, desc="Extracting India & Japan", unit="file"):
        if info.filename.lower().endswith(".zip"):
            local_zip = RAW_DIR / Path(info.filename).name
            if not local_zip.exists() or local_zip.stat().st_size != info.file_size:
                print(f"[DOWNLOAD] Extracting nested {info.filename} ({format_bytes(info.file_size)}) -> {local_zip}")
                with zf.open(info, "r") as src, open(local_zip, "wb") as dst:
                    while True:
                        chunk = src.read(CHUNK_SIZE)
                        if not chunk:
                            break
                        dst.write(chunk)
            print(f"[EXTRACT] Unpacking {local_zip.name} into {EXTRACTED_DIR}...")
            with zipfile.ZipFile(local_zip, "r") as inner_zf:
                inner_zf.extractall(EXTRACTED_DIR)
        else:
            zf.extract(info, path=EXTRACTED_DIR)


def is_country_extracted(country: str) -> bool:
    """Return True if a country folder already exists under data/extracted/."""
    direct = EXTRACTED_DIR / country
    if direct.exists() and any(direct.iterdir()):
        return True
    for candidate in EXTRACTED_DIR.rglob(country):
        if candidate.is_dir() and (candidate / "train").exists():
            return True
    return False


def try_remotezip_extract(download_url: str, needed_countries: list[str]) -> bool:
    """Inspect the remote zip and extract only needed_countries via HTTP range requests.

    Returns True on success, False if remotezip / range requests fail.
    """
    print(f"[REMOTEZIP] Connecting to Figshare archive for: {', '.join(needed_countries)}")
    try:
        with RemoteZip(download_url, timeout=60) as rz:
            all_infos = rz.infolist()
            print(f"[REMOTEZIP] Archive contains {len(all_infos):,} entries total.")

            selected = []
            country_bytes: dict[str, int] = {c: 0 for c in needed_countries}
            for info in all_infos:
                country = match_target_country(info.filename, needed_countries)
                if country is not None:
                    selected.append(info)
                    country_bytes[country] += info.file_size

            for country in needed_countries:
                print(f"  - {country}: {format_bytes(country_bytes[country])} uncompressed")

            if not selected:
                print("[WARN] No matching India/Japan entries found in remote archive.")
                return False

            print(f"[REMOTEZIP] Extracting {len(selected):,} files into {EXTRACTED_DIR}...")
            extract_selected_members(rz, selected)
            return True
    except (RemoteIOError, requests.RequestException, zipfile.BadZipFile, OSError) as exc:
        print(f"[WARN] remotezip failed ({exc}). Will fall back to full streaming download.")
        return False


def stream_download_fallback(download_url: str, dest_path: Path, expected_size: int | None) -> None:
    """Download the full archive to data/raw/ with resume support and a progress bar."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_suffix(dest_path.suffix + ".part")

    if dest_path.exists():
        local_size = dest_path.stat().st_size
        if expected_size is None or local_size == expected_size:
            print(f"[SKIP] {dest_path.name} already downloaded ({format_bytes(local_size)}).")
            return
        dest_path.rename(part_path)

    downloaded = part_path.stat().st_size if part_path.exists() else 0
    headers = {}
    mode = "wb"
    if downloaded > 0:
        headers["Range"] = f"bytes={downloaded}-"
        mode = "ab"
        print(f"[RESUME] Resuming {dest_path.name} from {format_bytes(downloaded)}...")
    else:
        print(f"[DOWNLOAD] Streaming {dest_path.name} ({format_bytes(expected_size)})...")

    with requests.get(download_url, headers=headers, stream=True, timeout=60) as resp:
        if downloaded > 0 and resp.status_code == 200:
            downloaded = 0
            mode = "wb"
        resp.raise_for_status()

        total = expected_size or (int(resp.headers["Content-Length"]) + downloaded if "Content-Length" in resp.headers else None)
        with open(part_path, mode) as out_file, tqdm(
            total=total,
            initial=downloaded,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc=dest_path.name,
        ) as pbar:
            for chunk in resp.iter_content(chunk_size=CHUNK_SIZE):
                if chunk:
                    out_file.write(chunk)
                    pbar.update(len(chunk))

    part_path.rename(dest_path)
    print(f"[DONE] Saved {dest_path}.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download and extract RDD2022 India and Japan datasets from Figshare."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show Figshare API URL, archive size, and target paths without downloading.",
    )
    args = parser.parse_args()

    download_url, remote_size = get_figshare_file_info()
    zip_path = RAW_DIR / ARCHIVE_NAME

    print("=== RDD2022 Figshare Download Plan ===")
    print(f"API source         : {FIGSHARE_API_URL}")
    print(f"Archive            : {ARCHIVE_NAME} ({format_bytes(remote_size)})")
    print(f"Download URL       : {download_url}")
    print(f"Fallback zip path  : {zip_path}")
    print(f"Extracted directory: {EXTRACTED_DIR}")
    print(f"Target countries   : {', '.join(TARGET_COUNTRIES)}")
    print()

    needed_countries = [c for c in TARGET_COUNTRIES if not is_country_extracted(c)]
    for country in TARGET_COUNTRIES:
        status = "EXISTS" if country not in needed_countries else "MISSING"
        print(f"  [{country}] {status}")

    if args.dry_run:
        print("\nDry run complete. No files were downloaded or extracted.")
        return

    if not needed_countries:
        print("\n[SKIP] Both India and Japan are already extracted.")
        return

    # 1) Try remotezip first (only downloads India & Japan entries)
    if try_remotezip_extract(download_url, needed_countries):
        print("\n[DONE] Extracted India and Japan via remotezip.")
        return

    # 2) Fallback: stream full archive to data/raw/ and extract only India & Japan
    stream_download_fallback(download_url, zip_path, remote_size)
    with zipfile.ZipFile(zip_path, "r") as zf:
        selected = [
            info
            for info in zf.infolist()
            if match_target_country(info.filename, needed_countries) is not None
        ]
        print(f"[EXTRACT] Extracting {len(selected):,} files for {', '.join(needed_countries)}...")
        extract_selected_members(zf, selected)

    print("\n[DONE] Extraction complete.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)
