"""
Memory-Efficient Spectrogram Data Generator

This module provides a custom data generator that loads spectrograms
on-the-fly during training instead of loading everything into RAM.

Why?
- Spectrograms are large (~500 KB each × 1000 files = 500 MB+)
- Loading all into RAM causes out-of-memory errors
- Generator loads only one batch at a time (e.g., 32 spectrograms)
- Memory usage: ~16 MB per batch instead of 500+ MB total

How It Works:
1. Generator knows the list of all spectrograms
2. During training, it loads only the current batch from disk
3. After processing batch, it's garbage collected
4. Next batch is loaded fresh from disk
5. This repeats for all batches in each epoch

Features:
- On-the-fly loading (minimal memory footprint)
- Automatic padding/truncation to fixed size
- Per-sample normalization
- Optional data augmentation
- Shuffle support for better training
"""

import numpy as np
import tensorflow as tf
from pathlib import Path


class SpectrogramDataGenerator(tf.keras.utils.Sequence):
    """
    Custom Keras data generator for spectrogram classification.

    Inherits from tf.keras.utils.Sequence which provides:
    - Automatic multiprocessing support
    - Thread-safe batch generation
    - Proper integration with model.fit()

    This generator loads spectrograms from disk during training,
    preventing memory overflow issues common with large datasets.
    """

    def __init__(
        self, df, spec_dir, target_length, batch_size=32, shuffle=True, augment=False
    ):
        """
        Initialise the data generator.

        Args:
            df: DataFrame with columns:
                - 'track_id': Unique track identifier
                - 'spectrogram_path': Relative path to .npy file
                - 'popularity_class': Label ('Low', 'Medium', or 'High')

            spec_dir: Base directory containing spectrogram .npy files
                      Example: 'data/processed/FMA/spectrograms'

            target_length: Target time dimension for all spectrograms
                          Shorter spectrograms are padded with zeros
                          Longer spectrograms are truncated
                          Example: 1293 for full length

            batch_size: Number of spectrograms to load per batch
                        Smaller = less memory, slower training
                        Larger = more memory, faster training
                        Typical values: 16, 32, 64

            shuffle: Whether to shuffle data after each epoch
                     True for training, False for validation/test

            augment: Whether to apply data augmentation
                     True for training (helps prevent overfitting)
                     False for validation/test (need consistent results)
        """

        # Store DataFrame and reset index for reliable integer indexing
        self.df = df.reset_index(drop=True)
        self.spec_dir = Path(spec_dir)
        self.target_length = target_length
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.augment = augment

        # Label mapping: Convert class names to integers
        # Low → 0, Medium → 1, High → 2
        self.label_to_idx = {"Low": 0, "Medium": 1, "High": 2}

        # Initialise array of indices for shuffling
        self.indexes = np.arange(len(self.df))

        # Shuffle indices if needed (first epoch)
        self.on_epoch_end()

    def __len__(self):
        """
        Return the number of batches per epoch.

        This is required by Keras to know how many batches to expect.
        Uses ceiling division to ensure all samples are included.

        Example: 997 samples, batch_size=32
                 → 997 / 32 = 31.15 → ceil(31.15) = 32 batches
                 Last batch will have 997 - (31×32) = 5 samples

        Returns:
            Integer number of batches
        """
        return int(np.ceil(len(self.df) / self.batch_size))

    def __getitem__(self, index):
        """
        Generate one batch of data.

        This method is called by Keras during training for each batch.
        The index parameter goes from 0 to len(self) - 1.

        Args:
            index: Batch index (0, 1, 2, ..., num_batches-1)

        Returns:
            X: Batch of spectrograms, shape (batch_size, 128, target_length, 1)
            y: Batch of labels (one-hot encoded), shape (batch_size, 3)
        """
        # Optional: Clear GPU memory cache before loading batch
        # This helps prevent memory fragmentation issues
        if hasattr(tf.config.experimental, "reset_memory_stats"):
            try:
                gpus = tf.config.list_physical_devices("GPU")
                if gpus:
                    tf.config.experimental.reset_memory_stats(gpus[0])
            except:
                pass
        # Calculate which samples belong to this batch
        start_idx = index * self.batch_size
        end_idx = min((index + 1) * self.batch_size, len(self.df))
        batch_indexes = self.indexes[start_idx:end_idx]

        # Load and process the spectrograms for this batch
        X, y = self._generate_batch(batch_indexes)

        return X, y

    def on_epoch_end(self):
        """
        Callback executed at the end of each epoch.

        If shuffle=True, this randomly reorders the indices.
        This ensures each epoch sees the data in a different order,
        which helps the model generalise better.
        """
        if self.shuffle:
            np.random.shuffle(self.indexes)

    def _generate_batch(self, batch_indexes):
        """
        Load and process a batch of spectrograms from disk.

        This is the core function that does the actual work:
        1. Load each spectrogram from .npy file
        2. Pad or truncate to target_length
        3. Normalise each spectrogram individually
        4. Optionally apply augmentation
        5. One-hot encode the labels

        Args:
            batch_indexes: Array of indices for samples in this batch

        Returns:
            X: Spectrogram batch, shape (batch_size, 128, target_length, 1)
            y: Label batch (one-hot), shape (batch_size, 3)
        """
        batch_size = len(batch_indexes)

        # Initialise empty arrays for this batch
        # X shape: (batch_size, height, width, channels)
        #         (batch_size, 128, target_length, 1)
        X = np.zeros((batch_size, 128, self.target_length, 1), dtype=np.float32)

        # y shape: (batch_size, num_classes)
        #         (batch_size, 3) for one-hot encoding
        y = np.zeros((batch_size, 3), dtype=np.float32)  # One-hot encoded

        # Process each sample in the batch
        for i, idx in enumerate(batch_indexes):
            row = self.df.iloc[idx]

            # === Step 1: Load spectrogram from disk ===
            spec_path = self.spec_dir / row["spectrogram_path"]
            spec = np.load(spec_path)

            # === Step 2: Pad or truncate to target_length ===
            if spec.shape[1] < self.target_length:
                # Spectrogram is too short → pad with zeros on the right
                pad_width = self.target_length - spec.shape[1]
                spec = np.pad(spec, ((0, 0), (0, pad_width)), mode="constant")
            elif spec.shape[1] > self.target_length:
                # Spectrogram is too long → truncate from the right
                spec = spec[:, : self.target_length]

            # Now spec.shape = (128, target_length)

            # === Step 3: Normalise spectrogram ===
            # Subtract mean and divide by standard deviation
            # This centers data around 0 with unit variance
            # +1e-8 prevents division by zero
            spec = (spec - np.mean(spec)) / (np.std(spec) + 1e-8)

            # === Step 4: Optional data augmentation ===
            if self.augment:
                spec = self._augment_spectrogram(spec)

            # === Step 5: Add channel dimension and store ===
            # CNNs expect shape (height, width, channels)
            # Spectrograms are grayscale → 1 channel
            X[i] = spec[..., np.newaxis]

            # === Step 6: One-hot encode the label ===
            # "Low" → [1, 0, 0]
            # "Medium" → [0, 1, 0]
            # "High" → [0, 0, 1]
            label_idx = self.label_to_idx[row["popularity_class"]]
            y[i, label_idx] = 1.0

        return X, y

    def _augment_spectrogram(self, spec):
        """
        Apply data augmentation to a spectrogram.

        Data augmentation creates variations of training data,
        helping the model generalize better and avoid overfitting.

        Two augmentation techniques:
        1. Time masking: Set random time segments to zero
           (Simulates missing/silent parts in audio)

        2. Frequency masking: Set random frequency bands to zero
           (Simulates frequency dropouts or noise)

        These are applied randomly (50% chance each) to add variety.

        Args:
            spec: Spectrogram array, shape (128, target_length)

        Returns:
            Augmented spectrogram with same shape
        """

        # Time masking (mask random time segments)
        if np.random.random() > 0.5:
            # Randomly choose mask width (1-20 time steps)
            mask_width = np.random.randint(1, 20)
            # Randomly choose where to start the mask
            mask_start = np.random.randint(0, spec.shape[1] - mask_width)
            # Set this time segment to zero (all frequencies)
            spec[:, mask_start : mask_start + mask_width] = 0

        # Frequency masking: Mask out random frequency bands
        if np.random.random() > 0.5:
            mask_height = np.random.randint(1, 10)
            mask_start = np.random.randint(0, spec.shape[0] - mask_height)
            spec[mask_start : mask_start + mask_height, :] = 0

        return spec


def find_max_spectrogram_length(df, spec_dir):
    """
    Scan through all spectrograms to find the maximum time dimension.

    This is useful for determining the target_length parameter.
    You want target_length to be >= max_length to avoid losing data.

    Args:
        df: DataFrame with 'spectrogram_path' column
        spec_dir: Directory containing .npy files

    Returns:
        Integer: Maximum width (time dimension) found

    Example usage:
        max_len = find_max_spectrogram_length(train_df, SPEC_DIR)
        print(f"Max length: {max_len}")  # e.g., 1293
        target_length = max_len  # Use this in generator
    """
    max_length = 0
    for idx, row in df.iterrows():
        spec_path = Path(spec_dir) / row["spectrogram_path"].replace(
            "spectrograms/", "fma_spectrograms/"
        )
        spec = np.load(spec_path)
        max_length = max(max_length, spec.shape[1])

    return max_length
