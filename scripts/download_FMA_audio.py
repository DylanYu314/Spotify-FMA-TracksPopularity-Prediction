"""
FMA Audio Download Script

This script downloads the FMA Small dataset (~8 GB of MP3 audio files)
from the official source and extracts it to the project directory.

What it does:
- Downloads fma_small.zip (7.2 GB compressed)
- Checks disk space before downloading
- Shows download progress
- Extracts ~8,000 MP3 audio files
- Handles corrupted downloads and partial files
- Cleans up ZIP file after extraction

Dataset: FMA Small
- 8,000 tracks of 30-second clips
- 8 balanced genres (including Hip-Hop)
- Total size: ~7.2 GB compressed, ~8 GB extracted
"""

import os
import sys
import shutil
from pathlib import Path
import urllib.request
import zipfile
from tqdm import tqdm

URL = "https://os.unil.cloud.switch.ch/fma/fma_small.zip"


# Assume this file lives in: <root>/scripts/download_fma_small.py
REPO_ROOT = Path(__file__).resolve().parents[1]
BASE_DIR = REPO_ROOT / "data" / "raw" / "FMA"
ZIP_PATH = BASE_DIR / "fma_small.zip"
EXTRACT_DIR = BASE_DIR / "fma_small"


class DownloadProgressBar(tqdm):
    def update_to(self, blocks=1, block_size=1, total_size=None):
        if total_size is not None:
            self.total = total_size
        self.update(blocks * block_size - self.n)


def download_with_progress(url, output_path):
    try:
        with DownloadProgressBar(
            unit="B", unit_scale=True, miniters=1, desc=output_path.name
        ) as t:
            urllib.request.urlretrieve(
                url,
                filename=output_path,
                reporthook=t.update_to,
            )
    except Exception as e:
        if output_path.exists():
            print(f"\nWARNING Download failed, removing partial file: {output_path}")
            try:
                output_path.unlink()
            except Exception as _:
                pass
        raise e


def has_audio_files(path: Path) -> bool:
    """
    Check if any .mp3 exists under the given path.
    """
    return any(path.rglob("*.mp3"))


def check_disk_space():
    """
    Check available disk space and ask user for confirmation.

    Downloads ~7.2 GB ZIP + extracts ~8 GB audio = ~15 GB total
    After cleanup (delete ZIP), final size is ~8 GB

    Exits the script if user declines to proceed.
    """

    BASE_DIR.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(BASE_DIR)
    free_gb = usage.free / (1024**3)

    print("=====================================================")
    print("[INFO] This will download and extract ~8 GB of data.")
    print(f"[INFO] Free space at {BASE_DIR}: {free_gb:.1f} GB")
    print("=====================================================")

    proceed = input("Do you want to continue? [y/N]: ").strip().lower()
    if proceed not in ("y", "yes"):
        print("Aborted by user.")
        sys.exit(0)


def main():
    """
    Main download and extraction workflow.

    Steps:
    1. Check if audio already exists (skip if yes)
    2. Check disk space and get user confirmation
    3. Download ZIP file (skip if already downloaded)
    4. Extract audio files
    5. Handle corrupted ZIP files
    6. Clean up ZIP file to save space
    """

    # Always act from repo root, even if user runs script from elsewhere
    os.chdir(REPO_ROOT)
    BASE_DIR.mkdir(parents=True, exist_ok=True)

    # === STEP 1: Check if audio already exists ===
    if EXTRACT_DIR.exists():
        if has_audio_files(EXTRACT_DIR):
            print(f"fma_small already exists at {EXTRACT_DIR}. Skipping download.")
            return
        else:
            # Directory exists but no MP3 files - probably corrupted extraction
            print(f"[WARNING] {EXTRACT_DIR} exists but no .mp3 files were found.")
            print("[WARNING] Will re-download and re-extract fma_small.")
            # Clean up broken folder
            try:
                shutil.rmtree(EXTRACT_DIR)
            except Exception as e:
                print(f"[WARNING] Failed to remove {EXTRACT_DIR}: {e}")

    # === STEP 2: Check disk space and get confirmation ===
    check_disk_space()

    # === STEP 3: Download ZIP file ===
    if ZIP_PATH.exists():
        print(f"Found existing ZIP at {ZIP_PATH}. Skipping download.")
    else:
        print("Downloading fma_small.zip...")
        download_with_progress(URL, ZIP_PATH)
        print(f"\nDownloaded to {ZIP_PATH}")

    # === STEP 4: Extract ZIP file ===
    print("Extracting...")
    try:
        with zipfile.ZipFile(ZIP_PATH, "r") as zip_ref:
            zip_ref.extractall(EXTRACT_DIR)
    except zipfile.BadZipFile:
        print("[ERROR] ZIP file is corrupted. Deleting and aborting.")
        try:
            ZIP_PATH.unlink()
        except Exception:
            pass
        print("Please run the script again to re-download.")
        sys.exit(1)

    print(f"Extracted to {EXTRACT_DIR}")

    # === STEP 5: Clean up ZIP file to save space ===
    print("Cleaning up...")
    try:
        ZIP_PATH.unlink()
    except FileNotFoundError:
        pass

    print("Done, fma_small audio is ready in data/raw/FMA/fma_small/")


if __name__ == "__main__":
    main()
