"""
FMA Metadata Download Script

This script downloads the FMA (Free Music Archive) metadata files from
the official source and extracts them to the project directory.

What it does:
- Downloads fma_metadata.zip from the Swiss university cloud
- Extracts CSV files containing track, artist, album, and genre information
- Shows progress bar during download
- Handles corrupted downloads
- Cleans up ZIP file after extraction

Output:
- Multiple CSV files with metadata about 106,574 FMA tracks
"""

import os
from pathlib import Path
import urllib.request
import zipfile
from tqdm import tqdm

URL = "https://os.unil.cloud.switch.ch/fma/fma_metadata.zip"

# Assume this file lives in: <repo>/scripts/download_fma_metadata.py
REPO_ROOT = Path(__file__).resolve().parents[1]

BASE_DIR = REPO_ROOT / "data" / "raw" / "FMA"
ZIP_PATH = BASE_DIR / "fma_metadata.zip"
META_DIR = BASE_DIR / "fma_metadata"


class DownloadProgressBar(tqdm):
    """
    Custom progress bar for file downloads.

    Shows download progress with file size and download speed.
    Inherits from tqdm.
    """

    def update_to(self, blocks=1, block_size=1, total_size=None):
        """
        Update the progress bar based on download progress.
        """
        if total_size is not None:
            self.total = total_size
        self.update(blocks * block_size - self.n)


def download_with_progress(url, output_path: Path):
    """
    Download a file from a URL with a progress bar.
    """
    # Create progress bar with byte units (B, KB, MB, GB)
    with DownloadProgressBar(
        unit="B", unit_scale=True, miniters=1, desc=output_path.name
    ) as t:
        urllib.request.urlretrieve(
            url,
            filename=output_path,
            reporthook=t.update_to,
        )


def main():
    """
    Main download and extraction workflow.

    Steps:
    1. Check if metadata already exists (skip if yes)
    2. Download ZIP file (skip if already downloaded)
    3. Extract CSV files
    4. Clean up ZIP file
    5. Handle any errors (corrupted files, etc.)
    """

    # Always work from the project root directory
    os.chdir(REPO_ROOT)
    print(f"Working from repo root: {REPO_ROOT}")
    BASE_DIR.mkdir(parents=True, exist_ok=True)

    # Skip everything if metadata CSVs already exist
    # Check: Does META_DIR exist AND contain any .csv files?
    if META_DIR.exists() and any(META_DIR.glob("*.csv")):
        print(f"FMA metadata already exists at {META_DIR}. Skipping download.")
        return

    # Skip download if ZIP already exists (maybe from previous run)
    if ZIP_PATH.exists():
        print(f"Found existing ZIP at {ZIP_PATH}. Skipping download.")
    else:
        print("Downloading fma_metadata.zip...")
        download_with_progress(URL, ZIP_PATH)
        print(f"\nDownloaded to {ZIP_PATH}")

    # Extract the ZIP file
    print("Extracting metadata...")
    META_DIR.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(ZIP_PATH, "r") as zf:
            zf.extractall(META_DIR)
    except zipfile.BadZipFile:
        print("[ERROR] fma_metadata.zip is corrupted. Deleting it.")
        try:
            ZIP_PATH.unlink()
        except FileNotFoundError:
            pass
        print("Please run this script again to re-download.")
        return

    print(f"Extracted to {META_DIR}")

    # Clean up: Delete the ZIP file to save space
    # We only need the extracted CSV files
    print("Cleaning up ZIP...")
    try:
        ZIP_PATH.unlink()
    except FileNotFoundError:
        pass

    print("Done! FMA metadata is ready.")


if __name__ == "__main__":
    main()
