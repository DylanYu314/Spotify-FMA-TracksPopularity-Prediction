"""
K-Means Clustering Analysis on FMA Popularity

This script performs exploratory clustering analysis on FMA track popularity
to understand natural groupings in the data.

Purpose:
- Test K-Means clustering with different k values (2, 3, 4, 5)
- Compare clustering results with our Equal-Frequency Binning approach
- Evaluate clustering quality using standard metrics
- Visualise how data naturally clusters vs. our manual binning

Key Metrics:
- Silhouette Score: Measures cluster separation (-1 to 1, higher is better)
- Davies-Bouldin Index: Measures cluster compactness (lower is better)

Output:
- Text report with clustering metrics
- Cluster assignments for k=3
- Visualisation comparing different k values
"""

import warnings
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# -------------------- Config --------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "processed" / "FMA" / "merged_fma_data.csv"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SEED = 2025
K_VALUES = [2, 3, 4, 5]


# -------------------- Main --------------------
def main():
    """
    Main clustering analysis workflow.

    Steps:
    1. Load FMA popularity data
    2. Test K-Means with different k values
    3. Compare with Equal-Frequency Binning
    4. Save results to files
    5. Create visualisations
    6. Display summary
    """

    print("\nK-Means Clustering on FMA Raw Popularity")
    print("=" * 50)

    # ===== STEP 1: Load Data =====
    print(f"\n1. Loading data")
    df = pd.read_csv(DATA_FILE, index_col=0)

    # Extract popularity values and reshape for sklearn
    # K-Means expects 2D array: (n_samples, n_features)
    # We have 1 feature (popularity), so shape is (n_samples, 1)
    popularity = df["track_popularity"].values.reshape(-1, 1)

    print(f"   Tracks: {len(popularity):,}")
    print(f"   Popularity range: [{popularity.min():.0f}, {popularity.max():.0f}]")
    print(f"   Mean: {popularity.mean():.0f}, Median: {np.median(popularity):.0f}")

    # ===== STEP 2: Test Different K Values =====
    print(f"\n2. Testing K-Means with k={K_VALUES}")

    results = []
    for k in K_VALUES:
        print(f"\n   k={k}:")

        # Fit K-Means clustering
        # n_init=10: Run algorithm 10 times with different initialisations
        # random_state=SEED: For reproducibility
        kmeans = KMeans(n_clusters=k, n_init=10, random_state=SEED)
        labels = kmeans.fit_predict(popularity)

        # Calculate clustering quality metrics

        # Silhouette Score: Measures how similar samples are to their own cluster
        # vs. other clusters. Range: -1 (worst) to 1 (best)
        # Values near 0: Overlapping clusters
        # Positive values: Well-separated clusters
        silhouette = silhouette_score(popularity, labels)

        # Davies-Bouldin Index: Ratio of within-cluster to between-cluster distances
        # Lower is better (0 is perfect)
        # Measures cluster compactness and separation
        davies_bouldin = davies_bouldin_score(popularity, labels)

        # Get cluster centers (mean popularity of each cluster)
        centers = kmeans.cluster_centers_.flatten()

        # Count samples in each cluster
        cluster_sizes = pd.Series(labels).value_counts().sort_index()

        print(f"     Silhouette Score: {silhouette:.4f} (higher is better, -1 to 1)")
        print(f"     Davies-Bouldin:   {davies_bouldin:.4f} (lower is better)")
        print(f"     Cluster centers:  {[f'{c:.0f}' for c in sorted(centers)]}")
        print(f"     Cluster sizes:    {cluster_sizes.to_dict()}")

        # Store results for comparison
        results.append(
            {
                "k": k,
                "silhouette": silhouette,
                "davies_bouldin": davies_bouldin,
                "centers": sorted(centers),
                "sizes": cluster_sizes.to_dict(),
                "labels": labels,
            }
        )

    # ===== STEP 3: Compare with Equal-Frequency Binning =====
    print("\n3. Comparing with Equal-Frequency Binning")
    # Calculate 33rd and 67th percentiles for 3 equal-sized bins
    q33 = np.percentile(popularity, 33.33)
    q67 = np.percentile(popularity, 66.67)

    # Create bins: [0, q33), [q33, q67), [q67, ∞)
    # digitize returns 0, 1, 2 for the three bins
    efb_labels = np.digitize(popularity.flatten(), bins=[q33, q67])

    # Calculate metrics for EFB approach
    efb_silhouette = silhouette_score(popularity, efb_labels)
    efb_davies_bouldin = davies_bouldin_score(popularity, efb_labels)

    print("   Equal-Frequency (3 bins):")
    print(f"     Bins: [0, {q33:.0f}), [{q33:.0f}, {q67:.0f}), [{q67:.0f}, ∞)")
    print(f"     Silhouette Score: {efb_silhouette:.4f}")
    print(f"     Davies-Bouldin:   {efb_davies_bouldin:.4f}")

    # Count samples in each bin
    efb_sizes = pd.Series(efb_labels).value_counts().sort_index()
    print(f"     Bin sizes:        {efb_sizes.to_dict()}")

    # ===== STEP 4: Save Results =====
    print("\n4. Saving results")

    # Create comprehensive text report
    output_file = RESULTS_DIR / "fma_kmeans_analysis.txt"
    with open(output_file, "w") as f:
        f.write("=" * 70 + "\n")
        f.write("K-MEANS CLUSTERING ON FMA RAW POPULARITY\n")
        f.write("=" * 70 + "\n\n")

        f.write(f"Data: {len(popularity):,} Hip-Hop tracks\n")
        f.write("Feature: track_popularity (raw listens)\n")
        f.write(f"Range: [{popularity.min():.0f}, {popularity.max():.0f}]\n\n")

        f.write("-" * 70 + "\n")
        f.write("K-MEANS RESULTS\n")
        f.write("-" * 70 + "\n\n")

        for r in results:
            f.write(f"k={r['k']}:\n")
            f.write(f"  Silhouette Score: {r['silhouette']:.4f}\n")
            f.write(f"  Davies-Bouldin:   {r['davies_bouldin']:.4f}\n")
            f.write(f"  Cluster Centers:  {[f'{c:.0f}' for c in r['centers']]}\n")
            f.write(f"  Cluster Sizes:    {r['sizes']}\n\n")

        f.write("-" * 70 + "\n")
        f.write("COMPARISON: EQUAL-FREQUENCY BINNING (k=3)\n")
        f.write("-" * 70 + "\n\n")
        f.write(f"  Silhouette Score: {efb_silhouette:.4f}\n")
        f.write(f"  Davies-Bouldin:   {efb_davies_bouldin:.4f}\n")
        f.write(
            f"  Bin Edges:        [0, {q33:.0f}), [{q33:.0f}, {q67:.0f}), [{q67:.0f}, ∞)\n"
        )
        f.write(f"  Bin Sizes:        {efb_sizes.to_dict()}\n\n")

        f.write("-" * 70 + "\n")
        f.write("INTERPRETATION\n")
        f.write("-" * 70 + "\n\n")

        # Find best k by silhouette
        best_k_sil = max(results, key=lambda x: x["silhouette"])
        best_k_db = min(results, key=lambda x: x["davies_bouldin"])

        f.write(
            f"Best k by Silhouette: k={best_k_sil['k']} (score={best_k_sil['silhouette']:.4f})\n"
        )
        f.write(
            f"Best k by Davies-Bouldin: k={best_k_db['k']} (score={best_k_db['davies_bouldin']:.4f})\n\n"
        )

        f.write(
            "Note: K-Means finds natural clusters based on distance minimization.\n"
        )
        f.write(
            "Equal-Frequency Binning ensures balanced class sizes for ML training.\n"
        )
        f.write("Both approaches are valid for different purposes.\n")

    print(f"   Text report: {output_file}")

    # Save cluster assignments for k=3 (most comparable to our approach)
    k3_result = [r for r in results if r["k"] == 3][0]
    assignments = pd.DataFrame(
        {
            "track_id": df.index,
            "popularity": popularity.flatten(),
            "kmeans_cluster": k3_result["labels"],
            "efb_bin": efb_labels,
        }
    )
    assignments_file = RESULTS_DIR / "fma_kmeans_k3_assignments.csv"
    assignments.to_csv(assignments_file, index=False)
    print(f"   Cluster assignments (k=3): {assignments_file}")

    # ===== STEP 5: Create Visualisations =====
    print("\n5. Creating visualisation")

    # Create 2×2 subplot grid for different k values
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle(
        "K-Means Clustering on FMA Popularity (Raw Listens)",
        fontsize=14,
        fontweight="bold",
    )
    # Plot histogram for each k value
    for idx, r in enumerate(results):
        ax = axes[idx // 2, idx % 2]

        # Create histogram with cluster colors
        for cluster in range(r["k"]):
            mask = r["labels"] == cluster
            cluster_data = popularity[mask]
            ax.hist(cluster_data, bins=50, alpha=0.6, label=f"Cluster {cluster}")

        # Add cluster centers as vertical lines
        for center in r["centers"]:
            ax.axvline(center, color="red", linestyle="--", linewidth=2, alpha=0.7)

        ax.set_xlabel("Popularity (listens)")
        ax.set_ylabel("Frequency")
        ax.set_title(f"k={r['k']} | Silhouette={r['silhouette']:.3f}")
        ax.legend()
        ax.set_xlim(0, np.percentile(popularity, 99))  # Trim outliers for better vis
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plot_file = RESULTS_DIR / "fma_kmeans_visualization.png"
    plt.savefig(plot_file, dpi=150, bbox_inches="tight")
    print(f"   Visualisation: {plot_file}")
    plt.close()

    # ===== STEP 6: Display Summary =====
    print("\n" + "=" * 50)
    print("ANALYSIS COMPLETE")
    print("=" * 50)

    print("\nMetric Comparison:")
    print(f"{'k':<5} {'Silhouette':>12} {'Davies-Bouldin':>16}")
    print("-" * 35)
    for r in results:
        print(f"{r['k']:<5} {r['silhouette']:>12.4f} {r['davies_bouldin']:>16.4f}")
    print(f"{'EFB':<5} {efb_silhouette:>12.4f} {efb_davies_bouldin:>16.4f}")

    print(f"\nBest by Silhouette: k={best_k_sil['k']} ({best_k_sil['silhouette']:.4f})")
    print(
        f"Best by Davies-Bouldin: k={best_k_db['k']} ({best_k_db['davies_bouldin']:.4f})"
    )

    print(f"\n Files saved to: {RESULTS_DIR}")
    print("   - fma_kmeans_analysis.txt")
    print("   - fma_kmeans_k3_assignments.csv")
    print("   - fma_kmeans_visualization.png")
    print()


if __name__ == "__main__":
    main()
