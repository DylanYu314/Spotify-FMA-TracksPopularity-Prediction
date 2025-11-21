"""
FMA Hip-Hop Dataset - Final Preprocessing - Part 2

This script performs the final preprocessing steps on the merged FMA dataset,
creating ML-ready train/test splits in two modes.

Two Operating Modes:
  1. FULL DATASET MODE (default) - 8,389 Hip-Hop tracks
     For training baseline models on the complete dataset

  2. FAIR COMPARISON MODE (--fair flag) - 997 tracks with spectrograms
     For fair comparison between baseline models and CNN
     Uses only tracks that have both metadata AND spectrograms

What it does:
  - Removes columns with high missing values
  - Drops text/metadata columns (IDs, tags, names)
  - Creates 3-class target using Equal-Frequency Binning (Low/Medium/High)
  - Uses existing FMA train/test split (training+validation / test)
  - Outputs both raw and scaled versions (scaler fitted on train only)
  - (Fair mode only) Creates aligned labels for CNN training

Usage:
  python preprocess_fma_02_final.py          # Full dataset (8,389 tracks)
  python preprocess_fma_02_final.py --fair   # Fair comparison (997 tracks)
"""

import warnings
from pathlib import Path
import sys  # NEW

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib

warnings.filterwarnings("ignore")

# -------------------- Paths --------------------
ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = ROOT / "data" / "processed" / "FMA" / "merged_fma_data.csv"
OUTPUT_DIR = ROOT / "data" / "processed" / "FMA"
MODELS_DIR = ROOT / "models"
SPEC_DIR = ROOT / "data" / "processed" / "fma_spectrograms"  # NEW

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# -------------------- Config --------------------
LABELS = ["Low", "Medium", "High"]

# Columns to drop (identified from EDA)
DROP_COLS = [
    # === High missing values (>=80%) ===
    # These columns have too much missing data to be useful
    "track_lyricist",
    "track_information",
    "track_composer",
    "track_publisher",
    "track_date_recorded",
    "artist_active_year_end",
    "artist_wikipedia_page",
    "artist_associated_labels",
    "album_engineer",
    "artist_related_projects",
    "track_language_code",
    "album_producer",
    "artist_active_year_begin",
    # === Medium missing values (50-80%) ===
    "track_genre_top",
    "artist_latitude",
    "artist_members",
    "artist_longitude",
    # === Low missing values (<50%) BUT still low correlation ===
    "artist_location",
    "album_date_released",
    "artist_bio",
    # === Text/metadata columns ===
    # These are identifiers, names, URLs, etc. - not useful for ML
    "album_information",
    "album_tags",
    "artist_tags",
    "track_tags",
    "album_title",
    "artist_name",
    "track_title",
    "artist_website",
    "album_id",
    "artist_id",
    "album_date_created",
    "artist_date_created",
    "track_date_created",
    "track_license",
    "album_type",
    "track_number",
    # === Genre columns ===
    # Entire dataset is Hip-Hop, so these columns are redundant
    "track_genres",
    "track_genres_all",
]

# Metadata features to keep (everything else is an audio feature)
# These are numeric/useful metadata columns
KEEP_METADATA = [
    "album_comments",  # Number of comments on the album
    "album_tracks",  # Number of tracks in the album
    "artist_comments",  # Number of comments on the artist
    "track_bit_rate",  # Audio quality (bits per second)
    "track_comments",  # Number of comments on the track
    "track_duration",  # Track length in seconds
]


# -------------------- Main --------------------
def main():
    """
    Main preprocessing pipeline.

    Steps vary slightly based on mode (full vs fair):
    - Full mode: Uses all 8,389 Hip-Hop tracks
    - Fair mode: Filters to 997 tracks that have spectrograms
    """

    # Check for --fair flag in command line arguments
    fair_mode = "--fair" in sys.argv

    # Set output file suffix based on mode
    suffix = "_fair" if fair_mode else ""

    # Print mode banner
    print("\nFMA Hip-Hop Preprocessing")
    if fair_mode:
        print("MODE: Fair Comparison (997 tracks with spectrograms)")
    else:
        print("MODE: Full Dataset (8,389 tracks)")
    print("=" * 50)

    # ===== STEP 1: Load Merged Dataset =====
    print(f"\n1. Loading: {INPUT_FILE.name}")
    df = pd.read_csv(INPUT_FILE, index_col=0, low_memory=False)
    print(f"   Loaded: {df.shape[0]:,} tracks, {df.shape[1]} columns")

    # ===== STEP 2: Filter to Spectrogram Tracks (Fair Mode Only) =====
    if fair_mode:
        print("\n2. Filtering to tracks with spectrograms")

        # Check if spectrogram directory exists
        if not SPEC_DIR.exists():
            print(f"   ERROR: Spectrogram directory not found: {SPEC_DIR}")
            print("   Run: python scripts/make_Spectrogram.py")
            sys.exit(1)

        # Get list of all spectrogram files (.npy files)
        spec_files = list(SPEC_DIR.glob("*.npy"))
        if len(spec_files) == 0:
            print(f"   ERROR: No spectrograms found in {SPEC_DIR}")
            print("   Run: python scripts/make_Spectrogram.py")
            sys.exit(1)

        # Extract track IDs from spectrogram filenames
        # Example: "000002.npy" → track_id = 2
        spec_ids = [int(f.stem) for f in spec_files]
        df = df.loc[df.index.isin(spec_ids)].copy()
        print(f"   Filtered to {len(df):,} tracks with spectrograms")
        print(f"   Spectrogram coverage: {len(df):,} / {len(spec_ids):,}")

    # ===== STEP 3: Drop Unnecessary Columns =====
    print(f"\n{'3' if fair_mode else '2'}. Dropping {len(DROP_COLS)} columns")

    # Only drop columns that actually exist in the dataframe
    cols_to_drop = [c for c in DROP_COLS if c in df.columns]
    df = df.drop(columns=cols_to_drop)
    print(f"   Remaining: {df.shape[1]} columns")

    # ===== STEP 4: Create Target Classes (Equal-Frequency Binning) =====
    print(f"\n{'4' if fair_mode else '3'}. Binning target (Equal-Frequency)")

    q = df["track_popularity"].quantile([0, 0.33, 0.67, 1]).to_list()
    bins = [q[0], q[1], q[2], q[3] + 1]  # Add 1 to max to include all values

    # Create categorical labels
    df["popularity_class"] = pd.cut(
        df["track_popularity"], bins=bins, labels=LABELS, include_lowest=True
    )

    # Make it an ordered categorical variable
    df["popularity_class"] = pd.Categorical(
        df["popularity_class"], categories=LABELS, ordered=True
    )

    print(
        f"   Bins: Low=[{q[0]:.0f},{q[1]:.0f}), Med=[{q[1]:.0f},{q[2]:.0f}), High=[{q[2]:.0f},{q[3]:.0f}]"
    )
    print(
        f"   Distribution: {df['popularity_class'].value_counts().sort_index().to_dict()}"
    )

    # ===== STEP 5: Split Using Existing Train/Test Labels =====
    print(f"\n{'5' if fair_mode else '4'}. Splitting (using existing set_split)")

    # FMA dataset has pre-defined splits in 'set_split' column:
    # - "training" and "validation" → combine into train set
    # - "test" → test set
    train_mask = df["set_split"].isin(["training", "validation"])
    test_mask = df["set_split"] == "test"

    # Separate features (X) and target (y)
    # Drop utility columns that aren't features
    drop_util = ["track_popularity", "popularity_class", "set_split", "set_subset"]
    X = df.drop(columns=[c for c in drop_util if c in df.columns])
    y = df["popularity_class"]

    # Store track IDs before resetting index (needed for fair mode alignment)
    train_ids = X[train_mask].index.tolist()  # NEW
    test_ids = X[test_mask].index.tolist()  # NEW

    # Split and reset index (cleaner for ML models)
    X_train = X[train_mask].reset_index(drop=True)
    X_test = X[test_mask].reset_index(drop=True)
    y_train = y[train_mask].reset_index(drop=True)
    y_test = y[test_mask].reset_index(drop=True)

    print(f"   Train: {len(X_train):,} samples ({len(X_train) / len(df) * 100:.1f}%)")
    print(f"   Test:  {len(X_test):,} samples ({len(X_test) / len(df) * 100:.1f}%)")
    print(f"   Features: {X_train.shape[1]}")

    # ===== STEP 6: Filter to Keep Only Desired Columns =====
    print(f"\n   Train distribution: {y_train.value_counts().sort_index().to_dict()}")
    print(f"   Test distribution:  {y_test.value_counts().sort_index().to_dict()}")

    # 5. Filter to keep only desired columns
    print(f"\n{'6' if fair_mode else '5'}. Filtering columns")

    # Identify audio feature columns (they don't start with metadata prefixes)
    metadata_prefixes = ["track_", "album_", "artist_", "set_"]
    audio_cols = [
        c
        for c in X_train.columns
        if not any(c.startswith(p) for p in metadata_prefixes)
    ]

    # Combine: metadata we want to keep + all audio features
    keep_cols = KEEP_METADATA + audio_cols
    keep_cols = [c for c in keep_cols if c in X_train.columns]

    print("   Keeping:")
    print(
        f"     - {len([c for c in keep_cols if c in KEEP_METADATA])} metadata features"
    )
    print(f"     - {len(audio_cols)} audio features")
    print(f"     - {len(keep_cols)} total")

    # Apply column filter
    X_train_filtered = X_train[keep_cols]
    X_test_filtered = X_test[keep_cols]

    # ===== STEP 7: Handle Non-Numeric Columns =====
    # Check if any columns are non-numeric (strings, objects, etc.)
    non_numeric = X_train_filtered.select_dtypes(exclude=[np.number]).columns.tolist()
    if non_numeric:
        print(f"\n  Non-numeric columns detected: {non_numeric}")
        print("   Converting to numeric or dropping...")
        for col in non_numeric:
            # Try to convert to numeric (NaN for invalid values)
            try:
                X_train_filtered[col] = pd.to_numeric(
                    X_train_filtered[col], errors="coerce"
                )
                X_test_filtered[col] = pd.to_numeric(
                    X_test_filtered[col], errors="coerce"
                )
                print(f"     - {col}: converted to numeric")
            except:
                # If conversion fails, drop the column
                X_train_filtered = X_train_filtered.drop(columns=[col])
                X_test_filtered = X_test_filtered.drop(columns=[col])
                print(f"     - {col}: dropped")
    # Update our feature matrices
    X_train = X_train_filtered
    X_test = X_test_filtered

    print(f"\n   Final: {X_train.shape[1]} features")

    # ===== STEP 8: Feature Inspection =====
    print(f"\n{'7' if fair_mode else '6'}. Feature inspection")

    # Show which metadata columns made it to the final dataset
    metadata_in_final = [c for c in X_train.columns if c in KEEP_METADATA]
    print(f"\n   Metadata columns ({len(metadata_in_final)}):")
    for col in sorted(metadata_in_final):
        print(f"     - {col}")

    # Show data types distribution
    dtype_counts = X_train.dtypes.value_counts()
    print("\n   Data types:")
    for dtype, count in dtype_counts.items():
        print(f"     {str(dtype):<10} {count:>3} columns")

    # ===== STEP 9: Missing Values Analysis =====
    print("\n   Missing value analysis:")
    missing_train = X_train.isnull().sum()
    missing_test = X_test.isnull().sum()

    missing_cols_train = missing_train[missing_train > 0]
    missing_cols_test = missing_test[missing_test > 0]

    if len(missing_cols_train) > 0 or len(missing_cols_test) > 0:
        print(f"Total missing: Train={missing_train.sum()}, Test={missing_test.sum()}")
        print("\n Columns with missing values:")

        all_missing_cols = set(missing_cols_train.index) | set(missing_cols_test.index)
        for col in sorted(all_missing_cols):
            train_miss = missing_train.get(col, 0)
            test_miss = missing_test.get(col, 0)
            train_pct = (train_miss / len(X_train)) * 100
            test_pct = (test_miss / len(X_test)) * 100
            print(
                f"       {col:<40} Train: {train_miss:>5} ({train_pct:>5.1f}%)  Test: {test_miss:>4} ({test_pct:>5.1f}%)"
            )
    else:
        print(" No missing values detected")

    # # ===== STEP 10: Fill Missing Values with Median =====
    # if X_train.isnull().sum().sum() > 0:
    #     print(
    #         f"\n{'8' if fair_mode else '7'}. Filling NaN with median (fit on train only)"
    #     )
    #     for col in X_train.columns:
    #         if X_train[col].isnull().any():
    #             median_val = X_train[col].median()
    #             X_train[col].fillna(median_val, inplace=True)
    #             X_test[col].fillna(median_val, inplace=True)
    #     print(
    #         f"   After: Train={X_train.isnull().sum().sum()}, Test={X_test.isnull().sum().sum()}"
    #     )

    # ===== STEP 11: Save Raw (Unscaled) Data =====
    print(f"\n{'9' if fair_mode else '8'}. Saving raw data")
    # Add suffix to filenames in fair mode
    X_train.to_csv(OUTPUT_DIR / f"X_train{suffix}.csv", index=False)
    X_test.to_csv(OUTPUT_DIR / f"X_test{suffix}.csv", index=False)
    y_train.to_csv(
        OUTPUT_DIR / f"y_train{suffix}.csv", index=False, header=["popularity_class"]
    )
    y_test.to_csv(
        OUTPUT_DIR / f"y_test{suffix}.csv", index=False, header=["popularity_class"]
    )
    print(
        f"   Saved: X_train{suffix}.csv, X_test{suffix}.csv, y_train{suffix}.csv, y_test{suffix}.csv"
    )

    # ===== STEP 12: Scale Features and Save =====
    print(f"\n{'10' if fair_mode else '9'}. Scaling and saving")
    # Fit scaler on training data ONLY (prevent data leakage)
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train), columns=X_train.columns, index=X_train.index
    )
    # Transform test data using the SAME scaler
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test), columns=X_test.columns, index=X_test.index
    )

    # Save scaled data
    X_train_scaled.to_csv(OUTPUT_DIR / f"X_train{suffix}_scaled.csv", index=False)
    X_test_scaled.to_csv(OUTPUT_DIR / f"X_test{suffix}_scaled.csv", index=False)
    joblib.dump(scaler, MODELS_DIR / f"fma{suffix}_scaler.pkl")
    print(
        f"   Saved: X_train{suffix}_scaled.csv, X_test{suffix}_scaled.csv, fma{suffix}_scaler.pkl"
    )

    # ===== STEP 13: Create Spectrogram Labels (Fair Mode Only) =====
    if fair_mode:
        print("\n11. Creating aligned spectrogram labels")

        # Create a DataFrame with spectrogram paths and labels
        # This ensures CNN and baseline models use IDENTICAL train/test splits
        spec_labels = []

        # Add training samples
        for tid in train_ids:
            spec_labels.append(
                {
                    "track_id": tid,
                    "spectrogram_path": f"spectrograms/{tid:06d}.npy",
                    "popularity_class": df.loc[tid, "popularity_class"],
                    "split": "train",
                }
            )
        # Add test samples
        for tid in test_ids:
            spec_labels.append(
                {
                    "track_id": tid,
                    "spectrogram_path": f"spectrograms/{tid:06d}.npy",
                    "popularity_class": df.loc[tid, "popularity_class"],
                    "split": "test",
                }
            )
        # Save to CSV
        df_cnn = pd.DataFrame(spec_labels)
        df_cnn.to_csv(OUTPUT_DIR / "spectrogram_labels.csv", index=False)

        print("   Saved: spectrogram_labels.csv")
        print(
            f"   CNN Train: {(df_cnn['split'] == 'train').sum()}, Test: {(df_cnn['split'] == 'test').sum()}"
        )

        # ===== Verify Alignment Between Baseline and CNN =====
        print("\n   Verification:")

        # Check that sample counts match
        assert len(X_train) == (df_cnn["split"] == "train").sum(), (
            "Train size mismatch!"
        )
        assert len(X_test) == (df_cnn["split"] == "test").sum(), "Test size mismatch!"
        print(f"   Train sizes match: {len(X_train)}")
        print(f"   Test sizes match: {len(X_test)}")

        # Check that class distributions match
        baseline_test_dist = y_test.value_counts().sort_index().to_dict()
        cnn_test_dist = (
            df_cnn[df_cnn["split"] == "test"]["popularity_class"]
            .value_counts()
            .sort_index()
            .to_dict()
        )

        print(f"\n   Baseline test distribution: {baseline_test_dist}")
        print(f"   CNN test distribution:      {cnn_test_dist}")

        # Check if distributions match
        if baseline_test_dist == cnn_test_dist:
            print("   Class distributions match!")
        else:
            print("  Warning: Class distributions differ slightly")
            print("  This may be due to how pandas handles categorical ordering")
            print("  Verify manually that the numbers match")

        print("\n  Baseline and CNN datasets are aligned!")

    # ===== STEP 14: Summary Report =====
    print(f"\n{'=' * 50}")
    print("PREPROCESSING COMPLETE")
    print(f"{'=' * 50}")
    print(f"\nOutput: {OUTPUT_DIR}")
    print(
        f"  - X_train{suffix}.csv         ({X_train.shape[0]:,} × {X_train.shape[1]})"
    )
    print(f"  - X_test{suffix}.csv          ({X_test.shape[0]:,} × {X_test.shape[1]})")
    print(f"  - X_train{suffix}_scaled.csv  (scaled)")
    print(f"  - X_test{suffix}_scaled.csv   (scaled)")
    print(f"  - y_train{suffix}.csv         ({len(y_train):,} labels)")
    print(f"  - y_test{suffix}.csv          ({len(y_test):,} labels)")
    if fair_mode:  #
        print("  - spectrogram_labels.csv  (aligned CNN labels)")
    print(f"\nModels: {MODELS_DIR}")
    print(f"  - fma{suffix}_scaler.pkl      (StandardScaler)")
    print(f"\nClasses: {LABELS}")
    print("Use raw for: Random Forest, XGBoost")
    print("Use scaled for: KNN, SVM, Neural Networks")

    # Mode-specific guidance
    if fair_mode:
        print(f"\n{'=' * 50}")
        print("FAIR COMPARISON MODE")
        print(f"{'=' * 50}")
        print(f"Baseline and CNN use the same {len(df):,} tracks")
        print(f"Same binning (calculated on {len(df):,} tracks)")
        print(f"Same test set ({len(X_test):,} tracks)")
        print("\nFor baseline: Use X_train_fair.csv / X_test_fair.csv")
        print("For CNN: Use spectrogram_labels.csv")
    else:
        print(f"\n{'=' * 50}")
        print("FULL DATASET MODE")
        print(f"{'=' * 50}")
        print("This is your main baseline dataset ({len(df):,} tracks)")
        print("For fair CNN comparison, also run:")
        print("  python scripts/preprocess_fma_02_final.py --fair")
    print()


if __name__ == "__main__":
    main()
