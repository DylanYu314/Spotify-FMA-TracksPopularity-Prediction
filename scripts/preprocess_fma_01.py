"""
FMA Initial Preprocessing - Part 1

This script prepares the FMA (Free Music Archive) metadata and audio features
for machine learning by loading, cleaning, and merging multiple CSV files.

What it does:
1. Loads tracks.csv and features.csv (both have complex multi-level headers)
2. Creates a target variable (track popularity based on listen count)
3. Flattens complex column headers for easier manipulation
4. Merges track metadata with audio features
5. Filters for Hip-Hop genre only
6. Exports merged dataset for further processing

Key Decisions:
- Uses 'track_listens' as popularity target (renamed to 'track_popularity')
- Drops other popularity metrics to prevent data leakage
- Focuses on Hip-Hop to match Spotify dataset scope
- Converts multi-level column names like ('track', 'listens') → 'track_listens'

Output: merged_fma_data.csv (Hip-Hop tracks only, ~8,389 tracks)
"""

import ast
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")

print("=" * 80)
print("INITIAL PREPROCESSING")
print("=" * 80)

# ==============================================================================
# 1. FIND PATHS
# ==============================================================================

# Automatically find project root (script location's parent directory)
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "FMA" / "fma_metadata" / "fma_metadata"
PROC_DIR = ROOT / "data" / "processed" / "FMA"

# Create output directory if it doesn't exist
PROC_DIR.mkdir(parents=True, exist_ok=True)

# Define input/output file paths
tracks_path = RAW_DIR / "tracks.csv"
features_path = RAW_DIR / "features.csv"
genres_path = RAW_DIR / "genres.csv"
output_file = PROC_DIR / "merged_fma_data.csv"

print("STEP 1: Set up Paths")
print("-" * 80)

# Verify that all input files exist
print("Input files:")
print(f"  tracks.csv:   {tracks_path.exists()}")
print(f"  features.csv: {features_path.exists()}")
print(f"  genres.csv:   {genres_path.exists()}")
print(f"\nOutput directory: {PROC_DIR}")
print(f"  Directory exists: {PROC_DIR.exists()}")
print()


# ==============================================================================
# 2. LOAD TRACKS.CSV
# ==============================================================================
# FMA tracks.csv has a special structure:
#   Row 0: Category level (album, artist, track, set)
#   Row 1: Field names (listens, favorites, genre_top, etc.)
#   Row 2+: Actual data (track_id in first column)
#
# Example column: ('track', 'listens') means "track category, listens field"
# Loading with header=[0,1] creates MultiIndex columns


print("STEP 2: Loading TRACKS.CSV")
print("-" * 80)

print("Loading with MultiIndex headers (2 levels: category, field)...")

tracks = pd.read_csv(
    tracks_path,
    header=[0, 1],  # Use first 2 rows as column headers
    index_col=0,  # First column (track_id) becomes the index
    low_memory=False,  # Avoid dtype warning for mixed types
)


print(f"  Loaded: {tracks.shape[0]:,} rows × {tracks.shape[1]} columns")
print(f"  Index: {tracks.index.name} (dtype: {tracks.index.dtype})")
print(f"  Column structure: {tracks.columns.nlevels}-level MultiIndex")
print()

# ==============================================================================
# 3. LOAD FEATURES.CSV
# ==============================================================================
# FMA features.csv has an even more complex structure:
#   Row 0: Feature group (chroma_cens, mfcc, spectral_centroid, etc.)
#   Row 1: Statistic type (kurtosis, mean, std, etc.)
#   Row 2: Feature number (01, 02, ..., 12)
#   Row 3+: Actual data (track_id in first column)
#
# Example column: ('mfcc', 'mean', '01') means "MFCC feature, mean statistic, coefficient 1"
# Loading with header=[0,1,2] creates 3-level MultiIndex columns

print("STEP 3: Loading FEATURE.CSV")
print("-" * 80)

print("Loading with MultiIndex headers (3 levels: feature, statistic, number)...")


features = pd.read_csv(
    features_path,
    header=[0, 1, 2],  # Use first 3 rows as column headers
    index_col=0,  # First column is track_id (becomes index)
    low_memory=False,
)

print(f"  Loaded: {features.shape[0]:,} rows × {features.shape[1]} columns")
print(f"  Index: {features.index.name} (dtype: {features.index.dtype})")
print(f"  Column structure: {features.columns.nlevels}-level MultiIndex")


# Display feature groups summary
feature_groups = features.columns.get_level_values(0).unique()
print(f"\nFeature groups ({len(feature_groups)} total):")
for i, group in enumerate(feature_groups, 1):
    # Count how many features belong to each group
    count = (features.columns.get_level_values(0) == group).sum()
    print(f"  {i:2d}. {group:25s} - {count:3d} features")
print()


# ==============================================================================
# 4. Create and Clean POPULARITY FEATURS
# ==============================================================================
# Our target variable is ('track', 'listens') - the number of times a track was played
# Other popularity-related columns exist (album listens, artist favorites, etc.)
# These must be dropped because they could leak information about track popularity

print("STEP 4: Create a Popularity target label")
print("-" * 80)

# Rename the target column from ('track', 'listens') to ('track', 'popularity')
if ("track", "listens") in tracks.columns:
    # Get column list as tuples
    new_columns = []
    for col in tracks.columns:
        if col == ("track", "listens"):
            new_columns.append(("track", "popularity"))
        else:
            new_columns.append(col)

    tracks.columns = pd.MultiIndex.from_tuples(new_columns)
    print("Renamed ('track', 'listens') -> ('track', 'popularity')")
else:
    print("Warning: ('track', 'listens') column not found")


# Drop all other popularity-related columns to prevent data leakage
# Data leakage = using information that wouldn't be available at prediction time
# For example: album_listens might correlate with track_listens, creating unfair advantage
pop_keywords = ["listen", "favorite", "interest"]

cols_to_drop = [
    col
    for col in tracks.columns
    if any(keyword in str(col).lower() for keyword in pop_keywords)
    and col != ("track", "popularity")  # Keep only our target variable
]

if cols_to_drop:
    print(
        f"\nDropping {len(cols_to_drop)} popularity-related columns to prevent leakage:"
    )
    for col in cols_to_drop:
        print(f"  - {col}")
    tracks.drop(columns=cols_to_drop, inplace=True)
    print("Removed unncessary popularity related features")
else:
    print("No additional popularity related features found")

print(f"\nRemaining columns: {tracks.shape[1]}")
print()


# ==============================================================================
# 5. VERIFY TRACK ID COMPATIBILITY
# ==============================================================================
# Before merging, ensure both datasets have compatible track IDs
# Check for: overlapping IDs, missing IDs, duplicate IDs


print("STEP 5: Verify Track ID ")
print("-" * 80)

tracks_ids = tracks.index
features_ids = features.index

print("Track ID counts:")
print(f"  tracks.csv:   {len(tracks_ids):,} IDs")
print(f"  features.csv: {len(features_ids):,} IDs")

# Calculate ID overlap using set operations
common_ids = tracks_ids.intersection(features_ids)
only_in_tracks = tracks_ids.difference(features_ids)
only_in_features = features_ids.difference(tracks_ids)

print("\nID overlap analysis:")
print(f"  Common IDs:           {len(common_ids):,}")
print(f"  Only in tracks.csv:   {len(only_in_tracks):,}")
print(f"  Only in features.csv: {len(only_in_features):,}")

# Check if we have a perfect match (ideal scenario)
if len(common_ids) == len(tracks_ids) == len(features_ids):
    print("\nPerfect match. All track IDs present in both files")
    print("Can proceed with inner join without data loss")
else:
    print("\nWarning. Track ID mismatch detected")

# Check for duplicate IDs (should be zero)
tracks_dups = tracks_ids.duplicated().sum()
features_dups = features_ids.duplicated().sum()

print("\nDuplicate ID check:")
print(f"  Duplicates in tracks.csv:   {tracks_dups}")
print(f"  Duplicates in features.csv: {features_dups}")
if tracks_dups == 0 and features_dups == 0:
    print("No duplicate IDs found")
print()


# ==============================================================================
# 6. FLATTEN MULTIINDEX  COLUMNS  FOR MERGING
# ==============================================================================
# MultiIndex columns like ('track', 'listens') are powerful but cumbersome
# We'll flatten them to simple strings like 'track_listens'
# This makes filtering, dropping, and manipulating columns much easier


def flatten_columns(df):
    """
    Convert MultiIndex columns to simple string names.

    Example transformations:
        ('track', 'listens') → 'track_listens'
        ('mfcc', 'mean', '01') → 'mfcc_mean_01'
        ('album', 'title') → 'album_title'

    Returns:
        DataFrame with flattened single-level column names
    """

    if isinstance(df.columns, pd.MultiIndex):
        # Join all levels with underscore, skip empty/None values
        df.columns = [
            "_".join([str(c) for c in col if c not in ("", None)]) for col in df.columns
        ]
    else:
        # Already flat, just ensure string type
        df.columns = df.columns.astype(str)
    return df


print("STEP 6: Flattening tracks and features headers")
print("-" * 80)

# Create flattened copies (keep originals in case needed for debugging)
print("Flattening tracks columns...")
tracks_flat = flatten_columns(tracks.copy())
print(f"  Before: {tracks.columns.nlevels}-level MultiIndex")
print(f"  After:  Single-level with {len(tracks_flat.columns)} columns")

print("\nFlattening features columns...")
features_flat = flatten_columns(features.copy())
print(f"  Before: {features.columns.nlevels}-level MultiIndex")
print(f"  After:  Single-level with {len(features_flat.columns)} columns")

# Show examples of flattened column names
print("\nExample flattened columns:")
print(f"  tracks:   {list(tracks_flat.columns[:3])}")
print(f"  features: {list(features_flat.columns[:3])}")
print()


# ==============================================================================
# 7. MERGE DATASETS
# ==============================================================================
# Combine track metadata and audio features into one DataFrame
# Use inner join to keep only tracks present in BOTH datasets
# lsuffix/rsuffix handle any overlapping column names (unlikely but safe)

print("STEP 7: Merging tracks and features")
print("-" * 80)

merged = tracks_flat.join(
    features_flat,
    how="inner",  # Keep only matching track IDs
    lsuffix="_track",  # Suffix for tracks columns if name collision
    rsuffix="_feature",  # Suffix for features columns if name collision
)

print("Merge completed")
print(
    f"  Input:  {tracks_flat.shape[1]} (tracks) + {features_flat.shape[1]} (features)"
)
print(f"  Output: {merged.shape[0]:,} rows × {merged.shape[1]} columns")

# Verify no data loss during merge
if merged.shape[0] == len(common_ids):
    print(f"No data loss: All {merged.shape[0]:,} common tracks retained")
else:
    lost = len(common_ids) - merged.shape[0]
    print(f"Warning: Lost {lost:,} tracks during merge")
print()


# ==============================================================================
# 8. FILTER BY HIP-HOP GENRE ONLY
# ==============================================================================
#  Narrow the dataset to Hip-Hop tracks to match our Spotify analysis
# Hip-Hop identification strategy:
#   1. Check 'track_genre_top' column for "Hip-Hop" string
#   2. Check 'track_genres' list for Hip-Hop genre IDs
#   3. Check 'track_genres_all' list for Hip-Hop family genre IDs
#   4. Include all Hip-Hop subgenres (Rap, Boom Bap, etc.)

print("STEP 8: Filtering for Hip-Hop genre")
print("-" * 80)

# Column names after flattening
col_genre_top = "track_genre_top"
col_genres = "track_genres"
col_genres_all = "track_genres_all"

# Verify required columns exist
print("Verifying genre columns exist...")
for col in [col_genre_top, col_genres, col_genres_all]:
    if col not in merged.columns:
        raise KeyError(f"Expected column '{col}' not found after merge")
print(f"Genre columns confirmed: {col_genre_top}, {col_genres}, {col_genres_all}")


# Load genre hierarchy from genres.csv
print("\nLoading genre taxonomy...")
genres = pd.read_csv(genres_path)
print(f"Loaded {len(genres)} genres")


# Build parent-child hierarchy dictionary
# This maps each parent genre ID to its list of child genre IDs
# Example: {21: [83, 100, ...]} means genre 21 has children 83, 100, etc.
hierarchy = genres.groupby("parent")["genre_id"].apply(list).to_dict()


def collect_descendants(parent_id, hierarchy, collected=None):
    """
    Recursively collect all descendant genre IDs from a parent genre.

    This function traverses the genre tree to find all subgenres.
    For example, Hip-Hop (21) includes:
      - Nerdcore (83)
      - Alternative Hip-Hop (100)
      - And all their children recursively

    Returns:
        Set of genre IDs including parent and all descendants
    """
    if collected is None:
        collected = set()

    # Add current genre
    collected.add(parent_id)

    # Recursively add all children
    children = hierarchy.get(parent_id, [])
    for child in children:
        collect_descendants(child, hierarchy, collected)

    return collected


# Find Hip-Hop genre ID (should be 21, but we'll look it up to be safe)
hiphop_row = genres[genres["title"].str.lower() == "hip-hop"]
if len(hiphop_row) == 0:
    raise ValueError("Hip-Hop genre not found in genres.csv")

hiphop_id = int(hiphop_row["genre_id"].values[0])
print(f"Hip-Hop genre ID: {hiphop_id}")

# Collect all Hip-Hop family genre IDs (including subgenres subgenres)
hiphop_family_ids = collect_descendants(hiphop_id, hierarchy)
print(f"Hip-Hop family: {len(hiphop_family_ids)} related genre IDs")
print(f"Example IDs: {sorted(list(hiphop_family_ids))[:10]}")


# Helper function to parse list-like strings in genre columns
def parse_list(cell):
    """
    Parse string representations of lists like '[21, 58]' into actual Python lists.

    The genre columns contain strings that look like lists: "[21, 58]"
    We need to convert these to actual lists: [21, 58]

    Returns:
        List of genre IDs, or empty list if parsing fails
    """
    if isinstance(cell, str):
        try:
            return ast.literal_eval(cell)
        except Exception:
            return []
    return cell if isinstance(cell, list) else []


# Apply list parsing to genre columns
print("\nParsing genre ID lists...")
genres_col = merged[col_genres].apply(parse_list)
genres_all_col = merged[col_genres_all].apply(parse_list)


# Build Hip-Hop filter mask using multiple criteria
print("Building Hip-Hop filter mask...")

# Criterion 1: 'track_genre_top' contains "hip" (case-insensitive)
mask_genre_top = (
    merged[col_genre_top].astype(str).str.lower().str.contains("hip", na=False)
)

# Criterion 2: 'track_genres' contains any Hip-Hop family ID
mask_genres = genres_col.apply(lambda lst: any(g in hiphop_family_ids for g in lst))

# Criterion 3: 'track_genres_all' contains any Hip-Hop family ID
mask_genres_all = genres_all_col.apply(
    lambda lst: any(g in hiphop_family_ids for g in lst)
)

# Combine with OR logic (track matches if ANY criterion is true)
is_hiphop = mask_genre_top | mask_genres | mask_genres_all


# Apply filter
merged_hiphop = merged[is_hiphop].copy()

print("\nFiltering complete:")
print(f"  Before: {len(merged):,} tracks (all genres)")
print(f"  After:  {len(merged_hiphop):,} tracks (Hip-Hop only)")
print(
    f"  Removed: {len(merged) - len(merged_hiphop):,} tracks ({(len(merged) - len(merged_hiphop)) / len(merged) * 100:.1f}%)"
)
print()


# ==============================================================================
# 9. EXPORT MERGED DATASET
# ==============================================================================
print("STEP 9: Exporting processed dataset")
print("-" * 80)

print(f"Saving to: {output_file}")
print(f"  Rows:    {merged_hiphop.shape[0]:,}")
print(f"  Columns: {merged_hiphop.shape[1]:,}")

# Export to CSV with track_id as index
merged_hiphop.to_csv(output_file)
print("Export complete")
print()


# ==============================================================================
# 10. SUMMARY REPORT
# ==============================================================================
print("=" * 80)
print("10. PREPROCESSING SUMMARY")
print("=" * 80)


print(f"""
Dataset Loading:
  - tracks.csv loaded:   {tracks.shape[0]:,} rows x {tracks.shape[1]} columns
  - features.csv loaded: {features.shape[0]:,} rows x {features.shape[1]} columns

Merge Results:
  - Merge completed:     {merged_hiphop.shape[0]:,} rows x {merged_hiphop.shape[1]} columns
  - Common track IDs:    {len(common_ids):,}

Output:
  - Merged dataset saved: {output_file}

""")

print("=" * 80)
print("PREPROCESSING 1 COMPLETE ")
print("=" * 80)
