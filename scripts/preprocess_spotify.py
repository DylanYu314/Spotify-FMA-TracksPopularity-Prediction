# scripts/preprocess_spotify.py
"""
Everything in a single file and  make sure it is reproducible preprocessing for the Spotify Hip-Hop subset.

Implements:
1. Filter for Hip-Hop tracks only
2. Create artist-level features (average popularity, track count, etc.)
3. Split data into 3 classes: Low/Medium/High popularity
4. Create train/test splits (80/20)
5. Create both raw and scaled versions of the data
6. (Optional) Run K-Means clustering analysis

Output:
- Raw data for tree-based models (Random Forest, XGBoost)
- Scaled data for distance-based models (KNN, SVM, Neural Networks)
- Trained scaler model
- (Optional) K-Means clustering results
"""

import os
import argparse
import warnings
import random
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score
import joblib

# -------------------- Reproducibility --------------------
SEED = 2025
np.random.seed(SEED)
random.seed(SEED)

# -------------------- Paths --------------------
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "spotify_tracks"  # raw dataset stored in this path
PROC_DIR = ROOT / "data" / "processed"  # outputs processed dataset here
SPLIT_DIR = ROOT / "data" / "splits"  # outputs train/test splits here
PROC_DIR.mkdir(parents=True, exist_ok=True)
SPLIT_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR = ROOT / "models"  # Trained models (.pkl files)
RESULTS_DIR = ROOT / "results"  # Results, metrics, clustering outputs


# -------------------- Columns (from EDA) --------------------
# These columns provide little useful information or are just identifiers
DROP_COLS = ["genre", "track_id", "track_name", "mode", "key", "time_signature"]

# The audio features we want to keep for our models
NUMERIC_COLS = [
    "acousticness",
    "danceability",
    "duration_ms",
    "energy",
    "instrumentalness",
    "liveness",
    "loudness",
    "speechiness",
    "tempo",
    "valence",
]
LABELS = ["Low", "Medium", "High"]  # 3 classes for Equal-Frequency Binning


# -------------------- Helpers functions--------------------


def load_raw_csv() -> Path:
    """
    Load the expected raw Spotify dataset file.
    """
    expected = RAW_DIR / "SpotifyFeatures.csv"

    if not expected.exists():
        raise FileNotFoundError(
            f"Expected raw dataset file not found:\n{expected}\n\n"
            f"Run the data loader first:\n    python3 {ROOT}/scripts/spotify_data_loader.py\n"
            f"And make sure the dataset file is named exactly: SpotifyFeatures.csv"
        )

    return expected


def engineer_artist_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create artist-level stats from popularity.

    For each track, we calculate:
    - Average popularity of all tracks by that artist
    - Standard deviation of popularity (consistency)
    - Total number of tracks by that artist


    Why?(From EDA) Artists with more tracks and higher average popularity
    tend to have more popular individual songs.

    Returns:
        Original DataFrame with 3 new columns added
    """
    g = df.groupby("artist_name")["popularity"]
    feat = pd.DataFrame(
        {
            "artist_avg_popularity": g.transform("mean"),
            # Fill NaN with 0 for artists with only 1 track (can't compute std)
            "artist_std_popularity": g.transform("std").fillna(0.0),
            "artist_track_count": g.transform("count"),
        }
    )
    return pd.concat([df, feat], axis=1)


def build_dataset(df: pd.DataFrame):
    """
    Transform raw Spotify data into ML-ready features and labels.

    Steps:
    1. Filter for Hip-Hop genre only
    2. Remove unnecessary columns
    3. Add artist-level features
    4. Create 3-class target using Equal-Frequency Binning
    5. Keep only numeric features

    Returns:
        X: Feature matrix (numeric columns only)
        y: Target labels (Low/Medium/High)
    """

    # Step 1: Keep only Hip-Hop tracks
    df = df.loc[df["genre"].eq("Hip-Hop")].copy()
    if df.empty:
        raise ValueError("No Hip-Hop tracks found!")

    # Step 2: Remove columns we don't need
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns], errors="ignore")

    # Step 3: Create artist features
    if "artist_name" in df.columns and "popularity" in df.columns:
        df = engineer_artist_features(df)
        # Drop artist_name (now encoded as numeric features)
        df = df.drop(columns=["artist_name"])

    # Step 4: Create 3 equal-sized popularity classes
    # This is called "Equal-Frequency Binning"
    # Find the 33rd and 67th percentile boundaries
    q = df["popularity"].quantile([0, 1 / 3, 2 / 3, 1]).to_list()
    bins = [
        int(np.floor(q[0])),
        int(np.floor(q[1])),
        int(np.floor(q[2])),
        int(np.ceil(q[3])),
    ]

    # Create categorical labels: Low, Medium, High
    y = pd.cut(
        df["popularity"], bins=bins, labels=LABELS, include_lowest=True, right=True
    )

    # Step 5: Prepare feature matrix (without the target variable)
    X = df.drop(columns=["popularity"])

    # Keep only numeric audio features and our engineered artist features
    keep = [c for c in X.columns if c in NUMERIC_COLS or c.startswith("artist_")]
    X = X[keep]

    return X, y


def split_train_test(X, y, test_ratio=0.2, seed=SEED):
    """

    Split data into training and testing sets.

    We use stratified splitting to ensure each class (Low/Medium/High)
    has the same proportion in both train and test sets.

    Returns:
        X_train, X_test, y_train, y_test
    """
    return train_test_split(X, y, test_size=test_ratio, random_state=seed, stratify=y)


def zscore_scale_train_only(X_tr, X_te):
    """
    Apply Z-score (standard) scaling to normalise features.

    Z-score scaling: (value - mean) / standard_deviation
    This makes all features have mean=0 and std=1

    We fit the scaler on training data ONLY,
    then apply it to both train and test. This prevents
    data leakage (test data influencing the scaling).

    """
    # Initialise StandardScaler (from sklearn)
    scaler = StandardScaler()

    # Fit on TRAIN only, then transform TRAIN
    X_tr_s = pd.DataFrame(
        scaler.fit_transform(X_tr), columns=X_tr.columns, index=X_tr.index
    )

    # Use same scaler to transform TEST
    X_te_s = pd.DataFrame(
        scaler.transform(X_te), columns=X_te.columns, index=X_te.index
    )
    return scaler, X_tr_s, X_te_s


def run_kmeans_exploration(y_train, y_test, seed=SEED):
    """
    Run K-Means clustering for exploratory analysis.

    This is NOT for prediction! It's to see how the data naturally
    groups into 3 clusters based on popularity scores alone.

    We compare:
    - K-Means clusters (unsupervised, based on raw popularity)
    - Our EFB classes (supervised, Low/Medium/High)

    This helps us understand if natural groupings match our
    manual class boundaries.

    Returns:
        kmeans: Fitted K-Means model
        train_labels: Cluster assignments for training data
        test_labels: Cluster assignments for test data
        metrics: Dictionary with silhouette score and Davies-Bouldin index
    """
    print("\nRunning K-Means clustering (k=3) for exploration")

    # Load the raw popularity scores (0-100)
    raw_csv = load_raw_csv()
    df_raw = pd.read_csv(raw_csv)
    df_hiphop = df_raw.loc[df_raw["genre"].eq("Hip-Hop")].copy()
    pop = df_hiphop["popularity"]

    # Get raw popularity values for our train/test splits
    y_train_cont = pop.loc[y_train.index].values.reshape(-1, 1)
    y_test_cont = pop.loc[y_test.index].values.reshape(-1, 1)

    # Fit K-Means clustering (k=3 clusters to match our 3 classes)
    kmeans = KMeans(n_clusters=3, n_init="auto", random_state=seed)
    train_labels = kmeans.fit_predict(y_train_cont)
    test_labels = kmeans.predict(y_test_cont)

    # Compute clustering quality metrics
    # Silhouette Score: -1 to 1, higher is better (how separated are clusters?)
    silhouette = silhouette_score(y_train_cont, train_labels)
    # Davies-Bouldin Index: Lower is better (how compact and separated?)
    db_index = davies_bouldin_score(y_train_cont, train_labels)

    print(f"Silhouette Score: {silhouette:.4f} (higher is better, range -1 to 1)")
    print(f"Davies-Bouldin Index: {db_index:.4f} (lower is better)")

    # Show how many samples ended up in each cluster
    cluster_counts = pd.Series(train_labels).value_counts().sort_index()
    print(f"Cluster distribution: {cluster_counts.to_dict()}")

    return (
        kmeans,
        train_labels,
        test_labels,
        {"silhouette": silhouette, "davies_bouldin": db_index},
    )


# -------------------- Main flow --------------------------------------------------------
def main(args):
    """
    Main preprocessing pipeline.

    Runs all steps in sequence:
    1. Load raw data
    2. Process and clean data
    3. Split into train/test
    4. Save raw versions
    5. Create and save scaled versions
    6. (Optional) Run K-Means analysis
    """

    # Step 1: Load the raw CSV file
    raw_csv = load_raw_csv()
    df = pd.read_csv(raw_csv)
    print(f"Loaded {len(df):,} tracks")

    # Step 2: Process the dataset
    print("\n2. Processing dataset")
    X, y = build_dataset(df)
    print(f"Hip-Hop tracks: {len(X):,}")
    print(f"Features: {len(X.columns)}")
    print(f"Classes: {y.value_counts().to_dict()}")

    # Step 3: Split into train and test sets (80/20 split)
    print("\n3. Splitting train/test (80/20)")
    X_train, X_test, y_train, y_test = split_train_test(
        X, y, test_ratio=args.test_ratio, seed=SEED
    )
    print(f"Train: {len(X_train):,} samples")
    print(f"Test:  {len(X_test):,} samples")

    # Step 4: Save RAW (unscaled) data
    # Use this for tree-based models: Random Forest, Decision Trees, XGBoost
    # These models don't need scaling!
    print("\n4. Saving raw (unscaled) data...")
    X_train.to_csv(PROC_DIR / "X_train.csv", index=False)
    X_test.to_csv(PROC_DIR / "X_test.csv", index=False)
    y_train.to_csv(PROC_DIR / "y_train.csv", index=False)
    y_test.to_csv(PROC_DIR / "y_test.csv", index=False)
    print(f"Saving X_train.csv, X_test.csv")
    print(f"Saving y_train.csv, y_test.csv")

    # Step 5: Create SCALED versions
    # Use this for distance-based models: KNN, SVM, Neural Networks
    # These models perform better with normalized features!
    print("\n5. Creating scaled versions...")
    scaler, X_train_scaled, X_test_scaled = zscore_scale_train_only(X_train, X_test)
    X_train_scaled.to_csv(PROC_DIR / "X_train_scaled.csv", index=False)
    X_test_scaled.to_csv(PROC_DIR / "X_test_scaled.csv", index=False)
    # Save the scaler so we can use it on new data later
    joblib.dump(scaler, MODELS_DIR / "scaler.pkl")
    print(f"Saving X_train_scaled.csv, X_test_scaled.csv")
    print(f"Saving scaler.pkl to /models/")

    # Step 6: K-Means clustering (OPTIONAL)
    # Only runs if you use the --kmeans flag
    if args.kmeans:
        kmeans, km_train, km_test, metrics = run_kmeans_exploration(
            y_train, y_test, seed=SEED
        )

        # Save K-Means model to models/
        joblib.dump(kmeans, MODELS_DIR / "kmeans_k3.pkl")

        # Save cluster assignments (which cluster each sample belongs to)
        pd.DataFrame({"cluster": km_train}, index=X_train.index).to_csv(
            RESULTS_DIR / "kmeans_train_clusters.csv"
        )
        pd.DataFrame({"cluster": km_test}, index=X_test.index).to_csv(
            RESULTS_DIR / "kmeans_test_clusters.csv"
        )

        # Save clustering quality metrics
        with open(RESULTS_DIR / "kmeans_metrics.txt", "w") as f:
            f.write(f"K-Means Clustering (k=3) Results\n")
            f.write(f"=" * 50 + "\n\n")
            f.write(f"Silhouette Score: {metrics['silhouette']:.4f}\n")
            f.write(
                f"(Measures cluster separation, range -1 to 1, higher is better)\n\n"
            )
            f.write(f"Davies-Bouldin Index: {metrics['davies_bouldin']:.4f}\n")
            f.write(f"(Measures cluster compactness, lower is better)\n\n")
            f.write(f"K-Means is fitted on the raw popularity scores (0–100).\n")

        print(f"kmeans_k3.pkl saved to models/")
        print(f"Cluster assignments saved to results/")
        print(f"kmeans_metrics.txt saved to results/")

        # Compare K-Means clusters to our manual Low/Medium/High classes
        print("\nComparing clusters to EFB popularity classes (Low/Medium/High):")
        comparison = pd.DataFrame(
            {"cluster": km_train, "popularity_class": y_train.values}
        )

        # Create a cross-tabulation showing overlap
        # e.g., "What % of Cluster 0 is Low/Medium/High popularity?"
        crosstab = (
            pd.crosstab(
                comparison["cluster"], comparison["popularity_class"], normalize="index"
            )
            * 100
        )
        # Save to results/
        crosstab.to_csv(RESULTS_DIR / "kmeans_vs_popularity.csv")
        print(f"kmeans_vs_popularity.csv saved to results/")

    # All done! Print summary
    print("\n" + "=" * 50)
    print("PREPROCESSING COMPLETE!")
    print("=" * 50)
    print("\nOUTPUT STRUCTURE:")
    print("\ndata/processed/  (Preprocessed datasets)")
    print("     - X_train.csv           (raw features, 13 columns)")
    print("     - X_test.csv            (for tree models: RF, XGBoost, etc.)")
    print("     - X_train_scaled.csv    (scaled features)")
    print("     - X_test_scaled.csv     (for KNN, SVM, Neural Networks, etc.)")
    print("     - y_train.csv           (target: Low/Medium/High)")
    print("     - y_test.csv")

    print("\nmodels/  (Trained models & transformers)")
    print("     - scaler.pkl        (fitted StandardScaler)")
    if args.kmeans:
        print("     - kmeans_k3.pkl     (fitted K-Means model)")
        print("\n  results/  (Clustering results & metrics)")
        print("     - kmeans_train_clusters.csv  (cluster assignments)")
        print("     - kmeans_test_clusters.csv")
        print("     - kmeans_metrics.txt         (clustering quality)")
        print("     - kmeans_vs_popularity.csv   (accuracy of clusters vs EFB classes)")
        print("K-Means results -> see results/kmeans_metrics.txt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Spotify Hip-Hop preprocessing + K-Means exploration"
    )
    ap.add_argument(
        "--test-ratio", type=float, default=0.2, help="Test fraction (default 0.2)"
    )
    ap.add_argument(
        "--kmeans",
        action="store_true",
        help="Run K-Means clustering (k=3) for exploration",
    )
    args = ap.parse_args()
    main(args)
