# Game-Analysis

DS340 Final Project

# Video Game Metacritic Score Prediction

A machine learning project comparing multiple regression models to predict video game Metacritic critic scores using game metadata.

## Project Overview

This project explores how well different ML algorithms can predict subjective game review scores based on available metadata (platform, developer, genre, release year, user scores, etc.). We compare four model types across three levels of feature engineering to understand both model behavior and the inherent predictability limits of review scores.


## File Descriptions

### `cleanData.py`
Centralized data preprocessing module used by all notebooks. Provides:
- **`get_data_and_pipeline()`**: Main function that loads data, applies feature engineering, and returns train/test splits with a preprocessor
- **Three feature engineering levels:**
  - `none`: Raw features with minimal cleaning
  - `medium`: Developer grouping + primary genre extraction
  - `high`: Medium + developer statistics (avg score, game count, std)
- **`evaluate()`**: Computes R², MAE, and RMSE metrics
- **`make_model_pipeline()`**: Wraps any sklearn model with the preprocessor

### `linear_regression.ipynb`
Trains linear regression models across all three feature levels. Includes:
- Baseline performance comparison
- Ablation experiments (feature importance via removal)

### `decision_tree.ipynb`
Decision tree analysis with comprehensive hyperparameter tuning:
- Grid search over `max_depth` and `min_samples_split`
- 5-fold cross-validation for parameter selection
- Comparison of ablation-based vs. Gini feature importance
- Overfitting analysis

### `random_forest.ipynb`
Random forest ensemble analysis:
- Hyperparameter tuning (`n_estimators`, `max_depth`, `min_samples_split`)
- Performance comparison across feature levels

### `mlp.ipynb`
Neural network analysis comparing three MLP architectures:
- **Basic**: Single hidden layer (100 neurons)
- **Medium**: Two hidden layers (100, 50)
- **Deep**: Three hidden layers (200, 100, 50)

Each architecture tested across all feature engineering levels (9 total combinations).

## Installation

1. Clone the repository

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Ensure `games-data.csv` is in the root directory.

## Usage

1. Run any notebook in order (cells are sequential):

2. Each notebook imports from `cleanData.py`, so ensure it's in the same directory.

3. All notebooks expect `games-data.csv` in the working directory.

## Requirements

- Python 3.10+
- See `requirements.txt` for package dependencies
