"""
Spectrogram Downsampling Utility (OPTIONAL)

This script creates downsampled versions of spectrograms to reduce
memory footprint during CNN training.

Use This:
ONLY use if STILL face memory issues after:
   1. Using the data generator (loads batches on-the-fly)
   2. Reducing batch size to 8 or 4
   3. Using the 'light' model architecture

What It Does:
- Reduces spectrogram dimensions using signal resampling
- Default: 128×1293 → 64×650
- Creates new .npy files with smaller dimensions
- Preserves the overall frequency/time patterns

Trade-offs:
Pros: Significantly reduces memory usage
Cons: May lose some fine-grained audio details
Cons: Slightly lower accuracy (typically 2-5%)

Memory Savings:
- Original: 128 × 1293 = 165,504 values × 4 bytes = ~645 KB per file
- Downsampled: 64 × 650 = 41,600 values × 4 bytes = ~162 KB per file
"""

import numpy as np
from pathlib import Path
from scipy import signal
import pandas as pd
from tqdm import tqdm


def downsample_spectrogram(spec, target_time_bins=None, target_freq_bins=None):
    """
    Downsample spectrogram to reduce memory footprint

    Args:
        spec: Input spectrogram (freq_bins, time_bins)
        target_time_bins: Target number of time bins (None = no change)
        target_freq_bins: Target number of frequency bins (None = no change)

    Returns:
        Downsampled spectrogram
    """
    # Downsample time axis
    if target_time_bins and spec.shape[1] > target_time_bins:
        spec = signal.resample(spec, target_time_bins, axis=1)

    # Downsample frequency axis
    if target_freq_bins and spec.shape[0] > target_freq_bins:
        spec = signal.resample(spec, target_freq_bins, axis=0)

    return spec.astype(np.float32)


def create_downsampled_spectrograms(
    input_dir,
    output_dir,
    labels_csv,
    target_time_bins=650,  # Half the original ~1293
    target_freq_bins=64,  # Half the original 128
):
    """
    Create downsampled versions of all spectrograms

    This reduces memory usage by ~75% (half time × half freq)

    Args:
        input_dir: Directory containing original spectrograms
        output_dir: Directory to save downsampled spectrograms
        labels_csv: Path to CSV file with spectrogram labels
        target_time_bins: Target time dimension
        target_freq_bins: Target frequency dimension
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load labels
    labels_df = pd.read_csv(labels_csv)

    print(f"Downsampling {len(labels_df)} spectrograms...")
    print(f"Target dimensions: ({target_freq_bins}, {target_time_bins})")
    print(f"Output directory: {output_dir}\n")

    failed_files = []

    for idx, row in tqdm(
        labels_df.iterrows(), total=len(labels_df), desc="Downsampling"
    ):
        try:
            # Load original spectrogram
            spec_path = input_dir / row["spectrogram_path"].replace(
                "spectrograms/", "fma_spectrograms/"
            )

            if not spec_path.exists():
                print(f"⚠️  File not found: {spec_path}")
                failed_files.append(str(spec_path))
                continue

            spec = np.load(spec_path)

            # Downsample
            spec_downsampled = downsample_spectrogram(
                spec,
                target_time_bins=target_time_bins,
                target_freq_bins=target_freq_bins,
            )

            # Save downsampled version
            output_path = output_dir / spec_path.name
            np.save(output_path, spec_downsampled)

        except Exception as e:
            print(f"❌ Error processing {spec_path}: {e}")
            failed_files.append(str(spec_path))

    print(f"\n✓ Downsampling complete!")
    print(f"  Processed: {len(labels_df) - len(failed_files)}/{len(labels_df)} files")
    print(f"  Saved to: {output_dir}")

    if failed_files:
        print(f"\n⚠️  Failed files: {len(failed_files)}")
        for f in failed_files[:5]:
            print(f"    - {f}")
        if len(failed_files) > 5:
            print(f"    ... and {len(failed_files) - 5} more")

    print(f"\nMemory reduction:")
    print(f"  Original typical size:  ~128 × 1293 = 165,504 values")
    print(
        f"  Downsampled size:       {target_freq_bins} × {target_time_bins} = "
        f"{target_freq_bins * target_time_bins:,} values"
    )
    print(
        f"  Reduction:              ~{100 * (1 - (target_freq_bins * target_time_bins) / (128 * 1293)):.1f}%"
    )

    # Update labels CSV to point to downsampled spectrograms
    print(f"\n⚠️  Remember to update your spectrogram paths in the notebook!")
    print(f"     Change SPEC_DIR to point to: {output_dir}")


if __name__ == "__main__":
    """
    Example usage - adjust paths as needed
    """
    from pathlib import Path

    # Adjust these paths to match your project structure
    ROOT = Path.cwd().parent if Path.cwd().name == "scripts" else Path.cwd()

    input_dir = ROOT / "data" / "processed"
    output_dir = ROOT / "data" / "processed" / "fma_spectrograms_downsampled"
    labels_csv = ROOT / "data" / "processed" / "FMA" / "spectrogram_labels.csv"

    # Check if files exist
    if not labels_csv.exists():
        print(f"❌ Labels file not found: {labels_csv}")
        print(f"   Please update the paths in this script.")
        exit(1)

    print("=" * 70)
    print("SPECTROGRAM DOWNSAMPLING UTILITY")
    print("=" * 70)
    print(f"\nConfiguration:")
    print(f"  Input directory:  {input_dir}")
    print(f"  Output directory: {output_dir}")
    print(f"  Labels CSV:       {labels_csv}")
    print(f"\nTarget dimensions: 64 × 650 (50% of original)")
    print(f"\nThis will reduce memory usage by ~75%")
    print(f"\nProceed? (y/n): ", end="")

    response = input().strip().lower()
    if response != "y":
        print("Aborted.")
        exit(0)

    create_downsampled_spectrograms(
        input_dir=input_dir,
        output_dir=output_dir,
        labels_csv=labels_csv,
        target_time_bins=650,
        target_freq_bins=64,
    )

    print("\n" + "=" * 70)
    print("NEXT STEPS")
    print("=" * 70)
    print("1. In your training notebook, update SPEC_DIR:")
    print(f"   SPEC_DIR = ROOT / 'data' / 'processed' / 'fma_spectrograms_downsampled'")
    print("\n2. Update target_length in the data generator:")
    print(f"   target_length = 650")
    print("\n3. Update input_shape when building the model:")
    print(f"   input_shape = (64, 650, 1)")
    print("\n4. Train the model as usual")
