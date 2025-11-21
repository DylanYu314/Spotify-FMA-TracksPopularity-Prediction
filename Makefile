# Makefile for Spotify & FMA Hip-Hop Popularity Prediction Pipeline
#
# This automates the full data pipeline from download to preprocessing.
# Run 'make help' to see all available commands.

# Default shell
SHELL := /bin/bash

# Python interpreter
PYTHON := python3

# Directories
SCRIPTS_DIR := scripts
DATA_DIR := data
NOTEBOOKS_DIR := notebooks

RAW_SPOTIFY := $(DATA_DIR)/raw/spotify_tracks
RAW_FMA := $(DATA_DIR)/raw/FMA
PROC_SPOTIFY := $(DATA_DIR)/processed
PROC_FMA := $(DATA_DIR)/processed/FMA
MODELS_DIR := models
RESULTS_DIR := results
SPLITS_DIR := $(DATA_DIR)/splits

# FMA output folders
FMA_SPEC_DIR := $(DATA_DIR)/processed/fma_spectrograms

# Model subdirectories
MODELS_SPOTIFY := $(MODELS_DIR)/spotify
MODELS_FMA := $(MODELS_DIR)/fma
MODELS_CNN := $(MODELS_DIR)/cnn

# Main targets
.PHONY: help install all spotify spotify_download spotify_preprocess verify_spotify fma fma_download fma_metadata fma_metadata_full fma_metadata_fair fma_spectrograms fma_downsample verify_fma train train_spotify train_fma train_cnn evaluate eval_spotify eval_fma eval_cnn compare_models clean clean-all




# ============================================================
# HELP - Show available commands

help:
	@echo "=========================================================="
	@echo "                DATA PIPELINE - HELP MENU                 "
	@echo "=========================================================="
	@echo ""
	@echo "Main commands:"
	@echo "  make all                Run ENTIRE PIPELINE (Spotify + FMA)"
	@echo "  make install            Install Python requirements"
	@echo ""
	@echo "Spotify pipeline:"
	@echo "  make spotify            Run full Spotify pipeline"
	@echo "  make spotify_download   Download Spotify dataset"
	@echo "  make spotify_preprocess Preprocess Spotify data"
	@echo "  make verify_spotify     Check Spotify outputs"
	@echo ""
	@echo "FMA pipeline:"
	@echo "  make fma                Run full FMA pipeline (download → spectrograms → metadata)"
	@echo "  make fma_download       Download FMA dataset"
	@echo "  make fma_spectrograms   Convert FMA audio → spectrograms (run FIRST!)"
	@echo "  make fma_metadata       Preprocess FMA metadata (asks for mode)"
	@echo "  make fma_metadata_full  Preprocess FMA (FULL: 8,389 tracks)"
	@echo "  make fma_metadata_fair  Preprocess FMA (FAIR: 997 tracks for CNN)"
	@echo "  make fma_downsample     [OPTIONAL] Downsample spectrograms"
	@echo "  make verify_fma         Check FMA outputs"
	@echo ""
	@echo "Evaluation (OPTIONAL - requires consent):"
	@echo "  make evaluate           Evaluate all models (asks for each)"
	@echo "  make eval_spotify       Evaluate Spotify models"
	@echo "  make eval_fma           Evaluate FMA models"
	@echo "  make eval_cnn           Evaluate CNN model"
	@echo "  make compare_models     Compare CNN vs baseline on FMA"
	@echo ""
	@echo "Maintenance:"
	@echo "  make clean              Delete ONLY processed data"
	@echo "  make clean-all          Delete ALL raw + processed data"
	@echo ""



# ============================================================
# INSTALL - Install Python dependencies
# ============================================================
install:
	@echo "====================================================="
	@echo "Installing Python dependencies..."
	@echo "====================================================="
	$(PYTHON) -m pip install -r requirements.txt
	@echo "Dependencies installed successfully!"
	@echo ""


# ============================================================
# SPOTIFY PIPELINE
# ============================================================
spotify: spotify_download spotify_preprocess verify_spotify
	@echo "====================================================="
	@echo "SPOTIFY PIPELINE COMPLETED SUCCESSFULLY!"
	@echo "====================================================="

spotify_download:
	@echo "====================================================="
	@echo "Downloading Spotify dataset from Kaggle..."
	@echo "====================================================="
	@mkdir -p $(RAW_SPOTIFY)
	$(PYTHON) $(SCRIPTS_DIR)/spotify_data_loader.py
	@echo "Dataset downloaded successfully!"
	@echo "Location: $(RAW_SPOTIFY)/SpotifyFeatures.csv"
	@echo ""

spotify_preprocess:
	@echo "====================================================="
	@echo "Preprocessing Spotify dataset..."
	@echo "====================================================="
	@if [ ! -f "$(RAW_SPOTIFY)/SpotifyFeatures.csv" ]; then \
		echo "Error: Raw dataset not found!"; \
		echo "Run 'make spotify_download' first"; \
		exit 1; \
	fi
	$(PYTHON) $(SCRIPTS_DIR)/preprocess_spotify.py --kmeans
	@echo "Preprocessing completed successfully!"
	@echo "Outputs saved to: $(PROC_SPOTIFY)/"
	@echo ""

verify_spotify:
	@echo "====================================================="
	@echo "Verifying Spotify outputs..."
	@echo "====================================================="
	@if [ -f "$(PROC_SPOTIFY)/X_train.csv" ]; then \
		echo "Spotify processed files found"; \
	else \
		echo "Missing Spotify processed files"; \
	fi
	@echo ""



# ============================================================
# FMA PIPELINE
# ============================================================
fma: fma_download fma_spectrograms fma_metadata verify_fma
	@echo "====================================================="
	@echo "FMA PIPELINE COMPLETED SUCCESSFULLY!"
	@echo "====================================================="

fma_download:
	@echo "====================================================="
	@echo "Downloading FMA dataset (audio + metadata)..."
	@echo "====================================================="
	$(PYTHON) $(SCRIPTS_DIR)/download_FMA_audio.py
	@echo "FMA audio ready at: $(RAW_FMA)/fma_small/"
	$(PYTHON) $(SCRIPTS_DIR)/download_fma_metadata.py
	@echo "FMA metadata ready at: $(RAW_FMA)/fma_metadata/"
	@echo ""

fma_metadata:
	@echo "====================================================="
	@echo "Preprocessing FMA metadata..."
	@echo "====================================================="
	@echo ""
	@if [ ! -d "$(FMA_SPEC_DIR)" ]; then \
		echo "WARNING: Spectrograms not found!"; \
		echo "Fair mode requires spectrograms to be generated first."; \
		echo "Run: make fma_spectrograms"; \
		echo ""; \
		read -p "Continue anyway? (y/N): " continue; \
		if [ "$$continue" != "y" ]; then \
			echo "Cancelled. Run 'make fma_spectrograms' first."; \
			exit 1; \
		fi; \
	fi
	@echo "Two modes available:"
	@echo "  1. Full dataset (8,389 tracks) - for baseline models"
	@echo "  2. Fair mode (997 tracks) - for CNN comparison [requires spectrograms]"
	@echo ""
	@read -p "Use fair mode? (y/N): " fair_mode; \
	if [ "$$fair_mode" = "y" ]; then \
		$(PYTHON) $(SCRIPTS_DIR)/preprocess_fma_01.py; \
		$(PYTHON) $(SCRIPTS_DIR)/preprocess_fma_02_final.py --fair; \
	else \
		$(PYTHON) $(SCRIPTS_DIR)/preprocess_fma_01.py; \
		$(PYTHON) $(SCRIPTS_DIR)/preprocess_fma_02_final.py; \
	fi
	@echo "FMA metadata preprocessing completed!"
	@echo "Outputs saved to: $(PROC_FMA)/"
	@echo ""

fma_spectrograms:
	@echo "====================================================="
	@echo "Converting FMA audio â†’ spectrograms..."
	@echo "====================================================="
	$(PYTHON) $(SCRIPTS_DIR)/make_Spectrogram.py
	@echo "Spectrograms saved at: $(FMA_SPEC_DIR)/"
	@echo ""

verify_fma:
	@echo "====================================================="
	@echo "Verifying FMA outputs..."
	@echo "====================================================="
	@echo "Metadata (for ML models):"
	@if [ -f "$(PROC_FMA)/X_train.csv" ]; then \
		echo "  FMA metadata processed files found"; \
	else \
		echo "  Missing FMA metadata files. Run: make fma_metadata"; \
	fi
	@echo ""
	@echo "Spectrograms (for CNN):"
	@if [ -d "$(FMA_SPEC_DIR)" ]; then \
		count=$$(ls -1 $(FMA_SPEC_DIR)/*.npy 2>/dev/null | wc -l); \
		echo "  Found $$count spectrogram files"; \
	else \
		echo "  No spectrograms found. Run: make fma_spectrograms"; \
	fi
	@echo ""


# ============================================================
# RUN EVERYTHING
# ============================================================

all: install spotify fma
	@echo "====================================================="
	@echo "✅ DATA PIPELINE COMPLETED (Spotify + FMA)"
	@echo "====================================================="
	@echo ""
	@echo "📁 Data outputs:"
	@echo "  Spotify:      $(PROC_SPOTIFY)/"
	@echo "  FMA Metadata: $(PROC_FMA)/"
	@echo "  FMA Spectrograms: $(FMA_SPEC_DIR)/"
	@echo ""
	@echo "📊 Pre-trained models available at:"
	@echo "  Spotify Models: $(MODELS_SPOTIFY)/"
	@echo "  FMA Models:     $(MODELS_FMA)/"
	@echo "  CNN Models:     $(MODELS_CNN)/"
	@echo ""
	@echo "📓 Evaluation notebooks:"
	@echo "  - $(NOTEBOOKS_DIR)/03_evaluate_spotify_models.ipynb"
	@echo "  - $(NOTEBOOKS_DIR)/04_evaluate_fma_models.ipynb"
	@echo "  - $(NOTEBOOKS_DIR)/05_evaluate_cnn_model.ipynb"
	@echo ""
	@echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
	@echo "Next steps (OPTIONAL):"
	@echo "  - To train models:    make train"
	@echo "  - To evaluate models: make evaluate"
	@echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
	@echo ""


# ============================================================
# CLEANING COMMANDS
# ============================================================
clean:
	@echo "====================================================="
	@echo "Cleaning processed data..."
	@echo "====================================================="
	@rm -rf $(PROC_SPOTIFY)/* $(PROC_FMA)/*
	@echo "Processed data deleted (raw data kept)."
	@echo ""

clean-all:
	@echo "====================================================="
	@echo "WARNING: This will delete ALL DATA (raw + processed)"
	@echo "====================================================="
	@read -p "Are you sure? (y/N): " confirm; \
	if [ "$$confirm" = "y" ]; then \
		rm -rf $(DATA_DIR)/*; \
		echo "All data removed."; \
	else \
		echo "Cancelled."; \
	fi
	@echo ""

# ============================================================
# FMA METADATA MODES
# ============================================================
fma_metadata_full:
	@echo "====================================================="
	@echo "Preprocessing FMA metadata (FULL MODE - 8,389 tracks)"
	@echo "====================================================="
	$(PYTHON) $(SCRIPTS_DIR)/preprocess_fma_01.py
	$(PYTHON) $(SCRIPTS_DIR)/preprocess_fma_02_final.py
	@echo "FMA metadata preprocessing completed!"
	@echo "Outputs saved to: $(PROC_FMA)/"
	@echo ""

fma_metadata_fair:
	@echo "====================================================="
	@echo "Preprocessing FMA metadata (FAIR MODE - 997 tracks)"
	@echo "====================================================="
	$(PYTHON) $(SCRIPTS_DIR)/preprocess_fma_01.py
	$(PYTHON) $(SCRIPTS_DIR)/preprocess_fma_02_final.py --fair
	@echo "FMA metadata preprocessing completed!"
	@echo "Output files have '_fair' suffix"
	@echo "Outputs saved to: $(PROC_FMA)/"
	@echo ""

fma_downsample:
	@echo "====================================================="
	@echo "Downsampling spectrograms for CNN training..."
	@echo "====================================================="
	$(PYTHON) $(SCRIPTS_DIR)/downsample_spectrograms.py
	@echo "Downsampled spectrograms ready!"
	@echo ""


# ============================================================
# TRAINING (OPTIONAL - Requires user consent)
# ============================================================
train:
	@echo "====================================================="
	@echo "🏋️  MODEL TRAINING (OPTIONAL)"
	@echo "====================================================="
	@echo ""
	@echo "Pre-trained models are already available in:"
	@echo "  - $(MODELS_SPOTIFY)/"
	@echo "  - $(MODELS_FMA)/"
	@echo "  - $(MODELS_CNN)/"
	@echo ""
	@read -p "Do you want to train models? (y/N): " train_confirm; \
	if [ "$$train_confirm" = "y" ]; then \
		$(MAKE) train_spotify; \
		$(MAKE) train_fma; \
		$(MAKE) train_cnn; \
	else \
		echo "Training skipped. Using pre-trained models."; \
	fi

train_spotify:
	@echo "====================================================="
	@echo "Training Spotify Models"
	@echo "====================================================="
	@echo ""
	@read -p "Train Spotify models? (y/N): " confirm; \
	if [ "$$confirm" != "y" ]; then \
		echo "Spotify training skipped."; \
		exit 0; \
	fi
	@echo "Please run training cells in: $(NOTEBOOKS_DIR)/03_evaluate_spotify_models.ipynb"
	@echo ""

train_fma:
	@echo "====================================================="
	@echo "Training FMA Models"
	@echo "====================================================="
	@echo ""
	@read -p "Train FMA models? (y/N): " confirm; \
	if [ "$$confirm" != "y" ]; then \
		echo "FMA training skipped."; \
		exit 0; \
	fi
	@echo "Please run training cells in: $(NOTEBOOKS_DIR)/04_evaluate_fma_models.ipynb"
	@echo ""

train_cnn:
	@echo "====================================================="
	@echo "⚠️  CNN MODEL TRAINING"
	@echo "====================================================="
	@echo ""
	@echo "⏱️  WARNING: This takes 2+ hours"
	@echo ""
	@read -p "Train CNN model? (y/N): " confirm; \
	if [ "$$confirm" != "y" ]; then \
		echo "CNN training skipped."; \
		exit 0; \
	fi
	@mkdir -p $(MODELS_CNN)
	jupyter nbconvert --to script $(NOTEBOOKS_DIR)/05_train_cnn.ipynb --output train_cnn_script
	$(PYTHON) train_cnn_script.py
	@echo "CNN training completed!"
	@echo ""


# ============================================================
# EVALUATION (OPTIONAL - Requires user consent)
# ============================================================
evaluate:
	@echo "====================================================="
	@echo "📊 MODEL EVALUATION (OPTIONAL)"
	@echo "====================================================="
	@echo ""
	@read -p "Do you want to run evaluations? (y/N): " eval_confirm; \
	if [ "$$eval_confirm" = "y" ]; then \
		$(MAKE) eval_spotify; \
		$(MAKE) eval_fma; \
		$(MAKE) eval_cnn; \
	else \
		echo "Evaluation skipped."; \
	fi

eval_spotify:
	@echo "====================================================="
	@echo "Evaluating Spotify Models"
	@echo "====================================================="
	@read -p "Evaluate Spotify models? (y/N): " confirm; \
	if [ "$$confirm" != "y" ]; then \
		echo "Spotify evaluation skipped."; \
		exit 0; \
	fi
	jupyter nbconvert --to notebook --execute $(NOTEBOOKS_DIR)/03_evaluate_spotify_models.ipynb --output 03_evaluate_spotify_models_executed.ipynb
	@echo "✓ Results: 03_evaluate_spotify_models_executed.ipynb"
	@echo ""

eval_fma:
	@echo "====================================================="
	@echo "Evaluating FMA Models"
	@echo "====================================================="
	@read -p "Evaluate FMA models? (y/N): " confirm; \
	if [ "$$confirm" != "y" ]; then \
		echo "FMA evaluation skipped."; \
		exit 0; \
	fi
	jupyter nbconvert --to notebook --execute $(NOTEBOOKS_DIR)/04_evaluate_fma_models.ipynb --output 04_evaluate_fma_models_executed.ipynb
	@echo "✓ Results: 04_evaluate_fma_models_executed.ipynb"
	@echo ""

eval_cnn:
	@echo "====================================================="
	@echo "Evaluating CNN Model"
	@echo "====================================================="
	@read -p "Evaluate CNN model? (y/N): " confirm; \
	if [ "$$confirm" != "y" ]; then \
		echo "CNN evaluation skipped."; \
		exit 0; \
	fi
	jupyter nbconvert --to notebook --execute $(NOTEBOOKS_DIR)/05_evaluate_cnn_model.ipynb --output 05_evaluate_cnn_model_executed.ipynb
	@echo "✓ Results: 05_evaluate_cnn_model_executed.ipynb"
	@echo ""

compare_models:
	@echo "====================================================="
	@echo "CNN vs Baseline Model Comparison"
	@echo "====================================================="
	@echo ""
	@echo "This compares CNN (spectrograms) vs baseline models"
	@echo "(525 features) on the same 997 FMA tracks."
	@echo ""
	@read -p "Run comparison? (y/N): " confirm; \
	if [ "$$confirm" != "y" ]; then \
		echo "Comparison skipped."; \
		exit 0; \
	fi
	jupyter nbconvert --to notebook --execute $(NOTEBOOKS_DIR)/06_cnn_vs_baseline_comparison.ipynb --output 06_cnn_vs_baseline_comparison_executed.ipynb
	@echo "✓ Results: 06_cnn_vs_baseline_comparison_executed.ipynb"
	@echo "✓ Charts: results/cnn_vs_baseline_comparison.png"
	@echo ""
