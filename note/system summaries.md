# System Pipeline Summaries

This document provides an overview of each script in the music popularity prediction pipeline, explaining what they do and how they fit into the overall workflow.

---
# 1. Spotify Dataset

## 1.1 Data Download Scripts

### `spotify_data_loader.py`

**Purpose**: Downloads the Spotify tracks dataset from Kaggle and prepares it for processing.

**What it does**:
- Connects to Kaggle using the `kagglehub` library
- Downloads the "Ultimate Spotify Tracks Database" dataset
- Handles both ZIP archives and loose CSV files
- Extracts/copies files to `data/raw/spotify_tracks/`
- Automatically locates the main CSV file (typically `SpotifyFeatures.csv`)

**Requirements**:
- Kaggle package
- Internet connection

**Output**:
- `data/raw/spotify_tracks/SpotifyFeatures.csv` - Raw Spotify dataset with ~232k tracks


---

## 1.2 Data Preprocessing Scripts

### `preprocess_spotify.py`

**Purpose**: Transforms raw Spotify data into ML-ready training and test sets with multiple output formats.

**What it does**:
1. **Filters Hip-Hop tracks** - Keeps only Hip-Hop genre from the full dataset
2. **Engineers artist features** - Creates 3 new features per track:
   - `artist_avg_popularity` - Average popularity of all artist's tracks
   - `artist_std_popularity` - Consistency of artist's popularity
   - `artist_track_count` - Total tracks by that artist
3. **Creates target classes** - Uses Equal-Frequency Binning (EFB) to split popularity into 3 balanced classes:
   - Low (bottom 33%)
   - Medium (middle 33%)
   - High (top 33%)
4. **Splits data** - Creates stratified 80/20 train/test split
5. **Generates two versions**:
   - Raw (unscaled) - For tree-based models
   - Scaled (Z-score normalized) - For distance-based models
6. **(Optional) K-Means clustering** - Exploratory analysis with `--kmeans` flag

**Key Features**:
- **Reproducible** - Fixed random seed (2025) ensures identical results
- **No data leakage** - Scaler fitted on training data only
- **Stratified splitting** - Maintains class balance in train/test

**Final Features** (13 total):
- **Audio features (10)**: acousticness, danceability, duration_ms, energy, instrumentalness, liveness, loudness, speechiness, tempo, valence
- **Artist features (3)**: artist_avg_popularity, artist_std_popularity, artist_track_count

**Requirements**:
- `data/raw/spotify_tracks/SpotifyFeatures.csv` (from `spotify_data_loader.py`)
- Python packages: pandas, numpy, scikit-learn, joblib

**Output Files**:

*Processed data* (`data/processed/`):
- `X_train.csv` / `X_test.csv` - Raw features (13 columns)
- `X_train_scaled.csv` / `X_test_scaled.csv` - Normalised features
- `y_train.csv` / `y_test.csv` - Target classes (Low/Medium/High)

*Models* (`models/`):
- `scaler.pkl` - Fitted StandardScaler for feature normalization
- `kmeans_k3.pkl` - (Optional) K-Means model for clustering

*Results* (`results/`):
- `kmeans_train_clusters.csv` - Cluster assignments for training data
- `kmeans_test_clusters.csv` - Cluster assignments for test data
- `kmeans_metrics.txt` - Silhouette score, Davies-Bouldin index
- `kmeans_vs_popularity.csv` - Comparison of clusters vs. EFB classes

**Example usage**:
```bash
# Standard preprocessing
python preprocess_spotify.py

# With K-Means clustering analysis
python preprocess_spotify.py --kmeans

# Custom train/test split (30% test)
python preprocess_spotify.py --test-ratio 0.3
```

---

# 2. FMA datasets

## 2.1 Data Download Scripts
### `download_fma_metadata.py`

**Purpose**: Downloads FMA (Free Music Archive) metadata files containing track, artist, album, and genre information.

**What it does**:
- Downloads `fma_metadata.zip` from Swiss university cloud (University of Lausanne)
- Displays download progress with file size and speed
- Extracts multiple CSV files with metadata
- Handles corrupted downloads automatically
- Cleans up ZIP file after successful extraction
- Skips download if files already exist

**Requirements**:
- Internet connection
- Python packages: tqdm, urllib

**Output Files** (`data/raw/FMA/fma_metadata/`):
- `tracks.csv` - Track metadata (106,574 tracks)
  - Track ID, title, artist, album
  - Duration, bit rate, play count...
- `genres.csv` - Genre hierarchy and taxonomy
  - 163 genres with parent-child relationships
  - Top-level and sub-genres
- `features.csv` - Audio features extracted from tracks
  - MFCCs (Mel-frequency cepstral coefficients)
  - Spectral features
  - Chroma features
  - Temporal features...
- `echonest.csv` - Additional audio features from Echo Nest API
  - Acousticness, danceability, energy
  - Speechiness, instrumentalness
  - Similar to Spotify features...
- .... etc


---
## 2.2 FMA Metadata Preprocessing Scripts

### `preprocess_fma_01.py`
**Order**: After first intial EDA on metadatas `/notebooks/01_FMA_Initial_EDA.ipynb`, apply intial preprocessing steps
**Purpose**: Part 1 of FMA preprocessing - loads, merges, and filters FMA metadata and audio features for Hip-Hop tracks.

**What it does**:
1. **Loads complex CSV files** - Handles multi-level column headers
   - `tracks.csv`: 2-level headers (category, field)
   - `features.csv`: 3-level headers (feature, statistic, number)
2. **Creates popularity target** - Uses `track_listens` as the target variable
3. **Removes data leakage** - Drops other popularity-related columns (album listens, artist favorites, etc.)
4. **Flattens column names** - Converts multi-level headers to simple strings
   - Example: `('track', 'listens')` → `'track_listens'`
5. **Merges datasets** - Combines track metadata with audio features on track_id
6. **Filters for Hip-Hop** - Uses genre taxonomy to identify all Hip-Hop tracks and subgenres

**Requirements**:
- `data/raw/FMA/fma_metadata/*.csv` (from `download_fma_metadata.py`)
- Python packages: pandas, numpy, ast

**Output**:
- `data/processed/FMA/merged_fma_data.csv` - Merged Hip-Hop dataset (~8,389 tracks)



### `preprocess_fma_02_final.py`
**Order**: After Second FINAL EDA on merged datasets `/notebooks/02_FMA_Comprehensive_EDA.ipynb`, apply final preprocessing steps
**Purpose**: Part 2 of FMA preprocessing - final cleaning, feature selection, and train/test split creation with two operating modes.

**Two Operating Modes**:
1. **Full Dataset Mode** (default) - 8,389 tracks for baseline models
2. **Fair Comparison Mode** (`--fair`) - 997 tracks with spectrograms for CNN comparison

**What it does**:
1. **Drops unnecessary columns** - Removes ~40 columns with high missing values or text data
2. **Creates target classes** - Equal-Frequency Binning (Low/Medium/High)
3. **Uses existing FMA split** - Official train (~88%) / test (~12%) division
4. **Filters to 524 features** - 6 metadata + 518 audio features
5. **Handles missing values** - Fills NaN with training median
6. **(Fair mode only)** Creates `spectrogram_labels.csv` for CNN alignment

**Final Features** (524 total):
- **Metadata (6)**: album_comments, album_tracks, artist_comments, track_bit_rate, track_comments, track_duration
- **Audio (518)**: Chroma (252), MFCC (140), Spectral (70), Tonnetz (42), RMSE (7), ZCR (7)

**Requirements**:
- `data/processed/FMA/merged_fma_data.csv` (from Part 1)
- (Fair mode) Spectrograms in `data/processed/FMA/spectrograms/`

**Output Files**:
- Full mode: `X_train.csv`, `X_test.csv`, `y_train.csv`, `y_test.csv`, `fma_scaler.pkl`
- Fair mode: Adds `_fair` suffix + `spectrogram_labels.csv`



---

## 2.3 CNN

### `download_FMA_audio.py`

**Purpose**: Downloads FMA Small dataset (8,000 audio clips) for spectrogram generation and CNN training.

**What it does**:
- Downloads `fma_small.zip` (7.2 GB)

**Requirements**:
- Internet connection
- ~15 GB free disk space (temporary during download+extraction)

**Dataset Details**:
- **Name**: FMA Small
- **Tracks**: 8,000 tracks × 30 seconds each

**Output**:
- `data/raw/FMA/fma_small/`
  - Organised in subdirectories (000/, 001/, 002/, etc.)
  - Files named by track ID (e.g., 000123.mp3)

---

---

### `make_Spectrogram.py`

**Purpose**: Converts MP3 audio files into log-mel spectrograms for CNN training.

**What it does**:
1. **Auto-downloads audio** - Calls `download_FMA_audio.py` if audio not found
2. **Loads MP3 files** - Resamples to 22,050 Hz and converts to mono
3. **Generates spectrograms** - Creates log-mel spectrograms using librosa
4. **Saves as NumPy arrays** - Efficient .npy format for CNN loading
5. **Handles corrupted files** - Logs and skips corrupted audio
6. **Smart skipping** - Only processes missing files by default

**What is a spectrogram?**
A spectrogram is a visual representation of audio:
- **X-axis**: Time (duration of the track)
- **Y-axis**: Frequency (pitch/tone)
- **Color**: Amplitude (loudness)
- CNNs can learn patterns from these 2D images (like image classification)

**Spectrogram Parameters**:
- **Sample rate**: 22,050 Hz (standard for music analysis)
- **FFT size**: 2,048 (frequency resolution)
- **Hop length**: 512 (time resolution)
- **Mel bins**: 128 (frequency bands)
- **Output shape**: (128, ~1293) - height × width varies per track

**Requirements**:
- FMA audio files (auto-downloaded if missing)
- Python packages: librosa, numpy, tqdm
- ~1 GB free space for spectrograms (997 files × ~1 MB each)

**Output**:
- `data/processed/FMA/spectrograms/` - Directory with .npy files
  - One file per track: `000123.npy`, `000456.npy`, etc.
  - Each file contains a (128, ~1293) float32 array
  - Ready for CNN data loader
- `data/processed/FMA/fma_corrupted_files.txt` - List of failed conversions (if any)

---

# 3. Exploratory Analysis Scripts

## `preprocess_spotify.py`
- k mean exploration is integrated in preprocess script, trigger by --kmean argument

## `kmean_fma.py`
**Purpose**: Performs K-Means clustering analysis on FMA popularity to explore natural data groupings and validate preprocessing choices.

**What it does**:
1. **Tests multiple k values** - Runs K-Means with k=2, 3, 4, 5 clusters
2. **Calculates clustering metrics** - Silhouette score and Davies-Bouldin index
3. **Compares with EFB** - Evaluates our Equal-Frequency Binning approach
4. **Creates visualizations** - Histograms showing cluster distributions
5. **Saves detailed results** - Text report and cluster assignments

Key insights:
- **K-Means**: Finds "natural" clusters (better metrics)
- **Equal-Frequency Binning**: Creates balanced classes (better for ML)
- Shows trade-off between cluster quality vs. class balance

**K Values Tested**:
- k=2: Binary split (popular vs unpopular)
- k=3: Matches our 3-class approach (Low/Medium/High)
- k=4: More granular groupings
- k=5: Maximum granularity tested

**Requirements**:
- `data/processed/FMA/merged_fma_data.csv` (from `preprocess_fma_01.py`)
- Python packages: pandas, numpy, scikit-learn, matplotlib

**Output Files** (`results/`):

*Text Report*:
- `fma_kmeans_analysis.txt` - Comprehensive analysis report
  - Clustering metrics for all k values
  - Cluster centers and sizes
  - Comparison with Equal-Frequency Binning
  - Interpretation and recommendations

*Data Files*:
- `fma_kmeans_k3_assignments.csv` - Per-track cluster assignments
  - Columns: track_id, popularity, kmeans_cluster, efb_bin
  - Allows comparing K-Means vs EFB on individual tracks

*Visualisations*:
- `fma_kmeans_visualization.png` - 2×2 grid showing:
  - Histogram for each k value (2, 3, 4, 5)
  - Color-coded clusters
  - Vertical lines at cluster centers
  - Silhouette scores in titles

---

# 4. CNN Memory Saving

## `cnn_model.py`

**Purpose**: Provides three pre-built CNN architectures for classifying spectrograms into Low/Medium/High popularity classes.

**Three Architecture Types**:

1. **Standard CNN** (Recommended)
   - 4 convolutional blocks (32 → 64 → 128 → 256 filters)
   - ~1-2 million parameters
   - Memory: ~2-4 GB GPU RAM
   - Training time: ~10-20 min/epoch
   - Good balance of performance and efficiency

2. **Light CNN** (Memory-Efficient)
   - 3 convolutional blocks (16 → 32 → 64 filters)
   - ~75% fewer parameters than standard
   - Memory: ~1-2 GB GPU RAM
   - Training time: ~5-10 min/epoch
   - Use if you have memory constraints

3. **Deep CNN** (Maximum Performance)
   - 5 convolutional blocks (32→32 → 64→64 → 128→128 → 256→256 → 512)
   - ~3-4× more parameters than standard
   - Memory: ~8+ GB GPU RAM
   - Training time: ~30-45 min/epoch
   - Best accuracy if you have powerful hardware

**Architecture Components**:
- **Conv2D**: Extract spatial patterns from spectrograms
- **BatchNormalization**: Stabilize training, speed convergence
- **MaxPooling2D**: Reduce spatial dimensions (2×2 pooling)
- **Dropout**: Prevent overfitting (0.25-0.5 rates)
- **GlobalAveragePooling2D**: More efficient than Flatten
- **Dense**: Final classification layers with softmax

**Input Shape**: `(128, 1293, 1)` or `(64, 650, 1)` for downsampled
**Output**: 3 classes with softmax activation

---

## `spectrogram_data_generator.py`

**Purpose**: Memory-efficient data generator that loads spectrograms on-the-fly during training instead of preloading everything into RAM.

**Why Use This?**
Problem:
- 1,000 spectrograms × ~500 KB each = 500+ MB RAM

Solution:
- Load only one batch at a time (e.g., 32 spectrograms = ~16 MB)
- After processing, batch is garbage collected
- Next batch loaded fresh from disk
- Total memory: ~16 MB instead of 500+ MB

**How It Works**:
1. Generator maintains list of all spectrogram file paths
2. During training, loads current batch from disk
3. Processes batch (pad/truncate, normalize, augment)
4. Returns batch to model
5. Repeats for all batches in epoch
6. Shuffles indices between epochs

**Key Features**:
- **On-the-fly loading**: Minimal memory footprint
- **Automatic padding/truncation**: Handles variable-length spectrograms
- **Per-sample normalization**: Centers data around 0
- **Data augmentation**: Time & frequency masking (optional)
- **Shuffle support**: Better training convergence
- **Keras-compatible**: Inherits from `tf.keras.utils.Sequence`

**Requirements**:
- `spectrogram_labels.csv` (from `preprocess_fma_02_final.py --fair`)
- Spectrogram .npy files
- Python packages: numpy, tensorflow

**Parameters**:
- `df`: DataFrame with track_id, spectrogram_path, popularity_class
- `spec_dir`: Base directory containing .npy files
- `target_length`: Fixed time dimension (e.g., 1293)
- `batch_size`: Number of samples per batch (16, 32, 64)
- `shuffle`: True for train, False for val/test
- `augment`: True for train, False for val/test

**Memory Savings Example**:
- Without generator: Load all 997 spectrograms = ~485 MB RAM
- With generator (batch_size=32): Load 32 spectrograms = ~16 MB RAM
- **Reduction: ~97% less memory usage**


---


### `downsample_spectrograms.py`

**Purpose**: Creates downsampled versions of spectrograms to further reduce memory usage (OPTIONAL - last resort).

**When to Use**:
ONLY use if you STILL face memory issues after:
1. Using the data generator
2. Reducing batch size to 8 or 4
3. Using the 'light' model architecture

**What It Does**:
- Reduces spectrogram dimensions using FFT-based resampling
- Default: 128×1293 → 64×650 (~75% reduction)
- Creates new .npy files in separate directory
- Preserves overall frequency/time patterns

**Downsampling Method**:
- Uses `scipy.signal.resample` (FFT-based)
- Better than simple decimation or interpolation
- Smoothly resamples signal while preserving patterns
- Separately downsamples time and frequency axes

**Memory Savings**:
- Original: 128 × 1293 = 165,504 values = ~645 KB per file
- Downsampled: 64 × 650 = 41,600 values = ~162 KB per file
- **Reduction: ~75% less memory per spectrogram**

**Requirements**:
- `spectrogram_labels.csv`
- Original spectrograms
- Python packages: numpy, scipy, pandas, tqdm

**Output**:
- `data/processed/FMA/spectrograms_downsampled/` - Downsampled .npy files
- Same filenames as originals
- New dimensions: (64, 650) instead of (128, 1293)
