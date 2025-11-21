import os
import zipfile
import shutil
import pandas as pd
import kagglehub


# ----------------------------- Setup -----------------------------

# Folder where this script located (so paths work no matter where you run it from)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Where we want the dataset files to stored
TARGET_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "../data/raw/spotify_tracks"))
os.makedirs(TARGET_DIR, exist_ok=True)

# Output path for dataset information file (the summary we'll generate later)
OUTPUT_PATH = os.path.abspath(os.path.join(SCRIPT_DIR, "data_summary.txt"))


# ---------------------- 1) Download from Kaggle ------------------

# Public datasets via kagglehub
print("==== Downloading dataset from Kaggle.... ====")
CACHE_PATH = kagglehub.dataset_download("zaheenhamidani/ultimate-spotify-tracks-db")
print("Downloaded to cache folder:", CACHE_PATH, "\n")


# ---------------------- 2) Extract / Copy files ------------------

# This dataset maybe in zip or loose files idk. Try to handle both.
for name in os.listdir(CACHE_PATH):
    src = os.path.join(CACHE_PATH, name)

    # If its a zip, unzip it into TARGET_DIR
    if zipfile.is_zipfile(src):
        print(f"Extracting: {name}")
        with zipfile.ZipFile(src, "r") as z:
            z.extractall(TARGET_DIR)

    # If its a file (e.g. CSV), copy it over to TARGET_DIR
    elif os.path.isfile(src):
        shutil.copy(src, TARGET_DIR)
        print(f"==== Copied: {name} → {TARGET_DIR} ====")

print("Dataset files prepared in:", TARGET_DIR, " ====\n")


# ---------------------- 3) Find a CSV to load --------------------

# We try to use a predictable name first, then fall back to the first CSV found.
preferred_csv = os.path.join(TARGET_DIR, "dataset.csv")

csv_path = None

if os.path.exists(preferred_csv):
    csv_path = preferred_csv
else:
    # Look for ANY .csv in TARGET_DIR
    for name in os.listdir(TARGET_DIR):
        if name.lower().endswith(".csv"):
            csv_path = os.path.join(TARGET_DIR, name)
            break

if not csv_path:
    raise FileNotFoundError(
        f"!!!!! No CSV files found in {TARGET_DIR}. Check the dataset contents."
    )

print("==== Loading CSV from:", csv_path, " ====\n")

# ---------------------- 4) Load with pandas ----------------------

df = pd.read_csv(csv_path)
