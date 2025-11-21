"""
CNN Model Architectures for Music Popularity Prediction

This module provides three different CNN architectures for classifying
music spectrograms into Low/Medium/High popularity classes.

Three Model Types:
1. Standard CNN - Balanced performance and memory (Our case but smaller than usual due to gpu cpu power)
2. Light CNN - Memory-efficient for limited GPU/RAM
3. Deep CNN - I nita maxwin

Architecture Components:
- Conv2D: Extract spatial patterns from spectrograms
- BatchNormalization: Stabilize training and speed convergence
- MaxPooling: Reduce spatial dimensions
- Dropout: Prevent overfitting
- GlobalAveragePooling: Reduce parameters vs Flatten
- Dense: Final classification layers

Input: Spectrogram (128, ~1293, 1) - height × width × channels
Output: 3 classes (Low/Medium/High popularity)
"""

import tensorflow as tf
from tensorflow.keras import layers, models


def build_cnn_model(input_shape, num_classes=3, model_type="standard"):
    """
    Main function to build CNN model with specified architecture type.

    It automatically selects the appropriate architecture based on the needs.

    Args:
        input_shape: Tuple (height, width, channels)
                     Example: (128, 1293, 1) for full spectrograms
                              (64, 650, 1) for downsampled spectrograms
        num_classes: Number of output classes (default: 3 for Low/Medium/High)
        model_type: Choose architecture:
                    - "standard": Balanced
                    - "light": Memory-efficient
                    - "deep": Maximum performance

    Returns:
        Uncompiled Keras model (need to compile it before training)

    Example usage:
        model = build_cnn_model((128, 1293, 1), num_classes=3, model_type="standard")
        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
    """
    if model_type == "light":
        return build_light_cnn(input_shape, num_classes)
    elif model_type == "deep":
        return build_deep_cnn(input_shape, num_classes)
    else:
        return build_standard_cnn(input_shape, num_classes)


def build_standard_cnn(input_shape, num_classes=3):
    """
    Standard CNN Architecture

    Architecture Overview:
    - 4 convolutional blocks (32 → 64 → 128 → 256 filters)
    - Each block: Conv2D → BatchNorm → MaxPool → Dropout
    - GlobalAveragePooling instead of Flatten (reduces parameters)
    - 1 Dense layer (128 units) before output

    Args:
        input_shape: (height, width, channels) - e.g., (128, 1293, 1)
        num_classes: Number of output classes (default: 3)

    Returns:
        Uncompiled Keras Sequential model
    """
    model = models.Sequential(
        [
            # ===== BLOCK 1: Initial feature extraction (32 filters) =====
            # Conv2D: Apply 32 different 3×3 filters to learn basic patterns
            # padding="same": Keep spatial dimensions same as input
            # activation="relu": Non-linearity (helps learn complex patterns)
            layers.Conv2D(
                32, (3, 3), activation="relu", padding="same", input_shape=input_shape
            ),
            # BatchNormalization: Normalize activations (faster training)
            layers.BatchNormalization(),
            # MaxPooling2D: Reduce spatial size by 2×2 (downsample)
            # This makes the network more efficient and translation-invariant
            layers.MaxPooling2D((2, 2)),
            # Dropout: Randomly drop 25% of neurons during training
            # This prevents overfitting by making network more robust
            layers.Dropout(0.25),
            # Block 2: 64 filters
            # ===== BLOCK 2: Learn more complex features (64 filters) =====
            layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            # ===== BLOCK 3: High-level features (128 filters) =====
            layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.3),
            # ===== BLOCK 4: Abstract representations (256 filters) =====
            layers.Conv2D(256, (3, 3), activation="relu", padding="same"),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.3),
            # ===== GLOBAL POOLING =====
            # GlobalAveragePooling2D: Average each feature map into single value
            # Much more efficient than Flatten + Dense
            # Reduces parameters and prevents overfitting
            layers.GlobalAveragePooling2D(),
            # ===== CLASSIFICATION HEAD =====
            # Dense layer: Learn final classification patterns
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.5),
            # Output layer: 3 neurons for 3 classes
            # Softmax: Converts to probabilities that sum to 1
            layers.Dense(num_classes, activation="softmax"),
        ]
    )

    return model


def build_light_cnn(input_shape, num_classes=3):
    """
    Lightweight CNN Architecture

    Use this if you have memory constraints or slower hardware.

    Differences from Standard:
    - Fewer filters per layer (16 → 32 → 64 vs 32 → 64 → 128 → 256)
    - Only 3 blocks instead of 4
    - Smaller dense layer (64 vs 128)
    Args:
        input_shape: (height, width, channels) - e.g., (128, 1293, 1)
        num_classes: Number of output classes (default: 3)

    Returns:
        Uncompiled Keras Sequential model
    """
    model = models.Sequential(
        [
            # Block 1: Start with fewer filters (16)
            layers.Conv2D(
                16, (3, 3), activation="relu", padding="same", input_shape=input_shape
            ),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.2),
            # Block 2: 32 filters
            layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.3),
            # Block 3: 64 filters (stop here, no 4th block)
            layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.3),
            # Global pooling
            layers.GlobalAveragePooling2D(),
            # Smaller dense layer (64 units)
            layers.Dense(64, activation="relu"),
            layers.Dropout(0.5),
            # Output layer
            layers.Dense(num_classes, activation="softmax"),
        ]
    )

    return model


def build_deep_cnn(input_shape, num_classes=3):
    """
    Deep CNN Architecture

    Enhancements over Standard:
    - 5 convolutional blocks instead of 4
    - 2 Conv2D layers per block (double depth)
    - Up to 512 filters in deepest layer
    - 2 dense layers (256 → 128) before output

    Args:
        input_shape: (height, width, channels) - e.g., (128, 1293, 1)
        num_classes: Number of output classes (default: 3)

    Returns:
        Uncompiled Keras Sequential model
    """

    model = models.Sequential(
        [
            # Block 1: Two conv layers with 32 filters each
            layers.Conv2D(
                32, (3, 3), activation="relu", padding="same", input_shape=input_shape
            ),
            layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            # Block 2: Two conv layers with 64 filters each
            layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
            layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            # Block 3: Two conv layers with 128 filters each
            layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
            layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.3),
            # Block 4: Two conv layers with 256 filters each
            layers.Conv2D(256, (3, 3), activation="relu", padding="same"),
            layers.Conv2D(256, (3, 3), activation="relu", padding="same"),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.3),
            # Block 5: One conv layer with 512 filters
            layers.Conv2D(512, (3, 3), activation="relu", padding="same"),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.4),
            # Global pooling
            layers.GlobalAveragePooling2D(),
            # Two dense layers for complex classification
            layers.Dense(256, activation="relu"),
            layers.Dropout(0.5),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.5),
            # Output layer
            layers.Dense(num_classes, activation="softmax"),
        ]
    )

    return model


def get_model_summary_info(model):
    """
    Get useful statistics about the model.

    This function extracts key information about model complexity
    that helps you understand memory and compute requirements.

    Args:
        model: Compiled or uncompiled Keras model

    Returns:
        Dictionary with:
        - total_params: Total number of parameters
        - trainable_params: Parameters that will be updated during training
        - non_trainable_params: Fixed parameters (e.g., BatchNorm stats)
        - num_layers: Number of layers in the model

    Example usage:
        model = build_standard_cnn((128, 1293, 1))
        info = get_model_summary_info(model)
        print(f"Total parameters: {info['total_params']:,}")
        print(f"Trainable: {info['trainable_params']:,}")
        print(f"Layers: {info['num_layers']}")
    """
    import numpy as np

    # Count trainable parameters (weights that will be learned)
    trainable_params = int(
        np.sum([np.prod(v.shape.as_list()) for v in model.trainable_weights])
    )
    # Count non-trainable parameters (e.g., BatchNormalization statistics)
    non_trainable_params = int(
        np.sum([np.prod(v.shape.as_list()) for v in model.non_trainable_weights])
    )

    return {
        "total_params": trainable_params + non_trainable_params,
        "trainable_params": trainable_params,
        "non_trainable_params": non_trainable_params,
        "num_layers": len(model.layers),
    }
