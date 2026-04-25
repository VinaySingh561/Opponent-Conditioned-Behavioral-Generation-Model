# Chess Player Personality Analysis

This repository contains the code for analyzing chess player personalities using machine learning models, including baseline reconstruction, personality VAE models, and result predictors.

## Key Components

- **Baseline Reconstruction**: `run_baseline_reconstruction.py` - Script for baseline chess game reconstruction
- **Personality Models**: Training scripts for personality analysis using VAE (Variational Autoencoder) models
- **Result Prediction**: Models to predict match outcomes based on player personalities
- **Paper Generation**: `generate_nature_paper.py` - Script to generate the research paper

## Structure

- `src/`: Core source code for data processing, models, and utilities
- `src_dynamic/`: Dynamic personality analysis models
- `evaluation_results/`: Results from model evaluations
- Notebooks: `interaction_analysis.ipynb`, `player_personality_dynamics.ipynb` for analysis and visualization

## Data

The data used in this project is available separately due to size constraints. Please refer to the data repository or releases for access to:
- Player game data
- Interaction datasets
- Trained model weights
- Evaluation metrics

## Usage

1. Install dependencies: `pip install -r requirements.txt`
2. Run baseline reconstruction: `python run_baseline_reconstruction.py`
3. Train models: Use the training scripts in the root directory
4. Generate paper: `python generate_nature_paper.py`

## Citation

If you use this code in your research, please cite the corresponding paper.