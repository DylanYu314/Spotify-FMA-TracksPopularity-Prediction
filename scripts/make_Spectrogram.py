"""
FMA Spectrogram Generator

This script converts MP3 audio files into log-mel spectrograms for CNN training.

What it does:
- Loads MP3 audio files from FMA Small dataset
- Converts each 30-second clip into a log-mel spectrogram
- Saves spectrograms as .npy files (NumPy arrays)
- Handles corrupted audio files
- Automatically downloads audio if not present
- Allows skipping already-converted files

What is a spectrogram?
- Visual representation of audio frequencies over time
- X-axis: Time
- Y-axis: Frequency
- Color: Amplitude (loudness)
- CNNs can learn patterns from these 2D images

Spectrogram Parameters:
- Sample rate: 22,050 Hz (standard for music analysis)
- FFT size: 2,048 (frequency resolution)
- Hop length: 512 (time resolution)
- Mel bins: 128 (frequency bands)
- Output shape: (128, ~1293) - varies slightly per track
"""

import os
import sys
from pathlib import Path

import librosa
import numpy as np
from tqdm import tqdm
import subprocess


# Assume this file lives in: <root>/scripts/make_Spectrogram.py
REPO_ROOT = Path(__file__).resolve().parents[1]

AUDIO_ROOT = REPO_ROOT / "data" / "raw" / "FMA" / "fma_small" / "fma_small"
OUT_DIR = REPO_ROOT / "data" / "processed" / "fma_spectrograms"
CORRUPT_LOG = REPO_ROOT / "data" / "processed" / "fma_corrupted_files.txt"


# ========== Spectrogram Parameters ==========
# These control the quality and resolution of the spectrograms

SR = 22050  # Sampling rate (Hz) - how many samples per second
# 22,050 Hz is standard for music (half of CD quality)

N_FFT = 2048  # FFT window size - how many samples to analyse at once
# Larger = better frequency resolution, worse time resolution

HOP_LENGTH = 512  # Hop length - how many samples to skip between windows
# Smaller = more time resolution, larger spectrograms

N_MELS = 128  # Number of mel frequency bins in the output
# Mel scale mimics how humans perceive pitch
# 128 is a good balance for music analysis


def ensure_audio_downloaded():
    """
    Check if FMA audio files exist. If not, download them automatically.

    This ensures the user doesn't need to manually run the download script.
    Makes the workflow smoother: just run this script and everything works
    """

    # Check if audio directory exists and contains MP3 files
    if AUDIO_ROOT.exists() and any(AUDIO_ROOT.rglob("*.mp3")):
        print(f"Found audio in {AUDIO_ROOT}")
        return

    # Audio not found - need to download
    print("FMA audio not found. Running download_fma_small.py")
    download_script = REPO_ROOT / "scripts" / "download_FMA_audio.py"

    if not download_script.exists():
        print(f"[ERROR] download script not found at {download_script}")
        sys.exit(1)

    # Call the download script using the same Python interpreter
    result = subprocess.run(
        [sys.executable, str(download_script)],
        cwd=REPO_ROOT,
    )

    # Check if download was successful
    if result.returncode != 0:
        print("[ERROR] Failed to download FMA audio. Aborting.")
        sys.exit(result.returncode)

    # Double-check that audio now exists
    if not (AUDIO_ROOT.exists() and any(AUDIO_ROOT.rglob("*.mp3"))):
        print("[ERROR] Audio still not found after download. Aborting.")
        sys.exit(1)


def make_log_mel(path: Path) -> np.ndarray:
    """
    Load an MP3 file and convert it to a log-mel spectrogram.

    Steps:
    1. Load audio file and resample to SR (22,050 Hz)
    2. Convert to mono (single channel)
    3. Compute mel spectrogram using STFT (Short-Time Fourier Transform)
    4. Convert power to decibels (log scale)

    Args:
        path: Path to MP3 file

    Returns:
        Log-mel spectrogram as float32 NumPy array
        Shape: (n_mels, time) = (128, ~1293)
        Time dimension varies slightly based on audio length
    """

    # Load audio file
    # - sr=SR: resample to 22,050 Hz
    # - mono=True: convert to single channel (stereo → mono)
    y, sr = librosa.load(path, sr=SR, mono=True)

    # Compute mel spectrogram
    # This converts time-domain audio to frequency-domain representation
    mel = librosa.feature.melspectrogram(
        y=y,  # Audio time series
        sr=sr,  # Sampling rate
        n_fft=N_FFT,  # FFT window size
        hop_length=HOP_LENGTH,  # Number of samples between windows
        n_mels=N_MELS,  # Number of mel bands
    )

    # Convert power spectrogram to decibel scale
    # - Humans perceive loudness logarithmically
    # - dB scale makes quieter sounds more visible
    # - ref=np.max normalizes to the loudest point in the clip
    log_mel = librosa.power_to_db(mel, ref=np.max)

    # Convert to float32 to save space (default is float64)
    return log_mel.astype(np.float32)


def track_id_from_path(p: Path) -> int:
    """
    Extract numeric track ID from MP3 filename.

    FMA audio files are named: 000123.mp3, 000456.mp3, etc.
    We extract the number to use as the track ID.

    Args:
        p: Path to MP3 file

    Returns:
        Track ID as integer (e.g., "000123.mp3" → 123)
    """
    return int(p.stem)


def get_existing_spectrogram_ids() -> set[int]:
    """
    Find all spectrograms that have already been created.

    This allows us to skip files that are already processed,
    saving time on subsequent runs.

    Returns:
        Set of track IDs that already have spectrograms
    """
    if not OUT_DIR.exists():
        return set()
    ids = set()
    for npy in OUT_DIR.glob("*.npy"):
        try:
            ids.add(int(npy.stem))
        except ValueError:
            continue
    return ids


def ask_recompute(existing_count: int) -> str:
    """
    Ask user what to do if spectrograms already exist.

    Options:
    1. Recompute all (delete existing and start fresh)
    2. Compute only missing (skip already-processed files)

    Args:
        existing_count: Number of existing spectrogram files

    Returns:
        "all" if user wants to recompute everything
        "missing" if user wants to only compute missing files
    """
    print("=" * 50)
    print(f" Found {existing_count} existing spectrogram files in {OUT_DIR}")
    print("=" * 50)
    choice = (
        input("Re-run conversion for ALL files (this will overwrite)? [y/N] ")
        .strip()
        .lower()
    )

    if choice in ("y", "yes"):
        return "all"
    else:
        return "missing"


def main():
    """
    Main spectrogram conversion workflow.

    Steps:
    1. Ensure audio is downloaded
    2. Check for existing spectrograms
    3. Ask user about recomputing (if spectrograms exist)
    4. Convert MP3 files to spectrograms
    5. Log any corrupted files
    6. Display summary statistics
    """

    # Always act from repo root (so relative paths are consistent)
    os.chdir(REPO_ROOT)
    print(f"Working from repo root: {REPO_ROOT}")

    # === STEP 1: Ensure audio is downloaded ===
    ensure_audio_downloaded()
    # Create output directory if it doesn't exist
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Delete old corruption log (start fresh each run)
    if CORRUPT_LOG.exists():
        CORRUPT_LOG.unlink()  # fresh log each run

    # === STEP 2: Find all MP3 files ===
    mp3_files = sorted(AUDIO_ROOT.glob("*/*.mp3"))
    if not mp3_files:
        print(f"[ERROR] No .mp3 files found under {AUDIO_ROOT}")
        sys.exit(1)

    # === STEP 3: Check for existing spectrograms ===
    existing_ids = get_existing_spectrogram_ids()
    mode = "missing"
    if existing_ids:
        # Spectrograms already exist - ask user what to do
        mode = ask_recompute(len(existing_ids))
        if mode == "all":
            # User wants to recompute everything - delete existing files
            for npy in OUT_DIR.glob("*.npy"):
                try:
                    npy.unlink()
                except Exception:
                    pass
            existing_ids = set()  # reset

    # === STEP 4: Convert MP3 files to spectrograms ===
    total = len(mp3_files)
    converted = 0  # Successfully converted
    skipped_existing = 0  # Already existed (skipped)
    corrupted = 0  # Failed to convert

    print(f"Found {len(mp3_files)} audio files. Converting to spectrograms")
    print(f"Output directory: {OUT_DIR}")

    # Process each MP3 file with a progress bar
    for mp3 in tqdm(mp3_files, desc="Converting"):
        # Get track ID from filename
        tid = track_id_from_path(mp3)
        out_path = OUT_DIR / f"{tid:06d}.npy"

        # If mode == "missing", skip files we already processed
        if mode == "missing" and tid in existing_ids and out_path.exists():
            skipped_existing += 1
            continue

        try:
            # Convert to spectrogram
            spec = make_log_mel(mp3)

            # Save as NumPy array (.npy file)
            # This is efficient for loading in CNN training
            np.save(out_path, spec)

            converted += 1
        except Exception as e:
            # Something went wrong (corrupted audio, etc.)
            corrupted += 1

            # log corrupted file
            with open(CORRUPT_LOG, "a") as f:
                f.write(f"{mp3}\n")

            # Print warning (won't interfere with progress bar)
            print(f"[WARNING] Failed on {mp3}: {e}")

    # === STEP 5: Display summary ===
    print("\n" + "=" * 50)
    print("SPECTROGRAM CONVERSION SUMMARY")
    print("=" * 50)
    print(f"  Total audio files:        {total}")
    print(f"  Newly converted:          {converted}")
    print(f"  Skipped (already exist):  {skipped_existing}")
    print(f"  Corrupted / failed:       {corrupted}")

    if CORRUPT_LOG.exists():
        print("\n  Corrupted file list:    {CORRUPT_LOG}")


if __name__ == "__main__":
    main()
