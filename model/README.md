```markdown
# Cellulose Prediction Models (β and β-α)

Machine learning models for predicting cellulose-related parameters (β and β-α) of ionic liquids using Morgan fingerprints and GroupKFold cross-validation.

## Overview

This repository contains two scripts for training and evaluating regression models:

- **β prediction**: Predicts the β parameter.
- **β-α prediction**: Predicts the β-α parameter.

Both scripts use the same pipeline:

- Morgan fingerprints (radius=2, 1024 bits) for cations and anions
- Temperature as an additional feature
- GroupKFold (5-fold) grouped by ion pairs to prevent data leakage
- Multiple models: Random Forest, SVR, Decision Tree, Gradient Boosting, XGBoost
- Model weights are saved using `joblib`
- Cross-validation results and plot data are exported to Excel

## Requirements

```bash
pip install pandas scikit-learn rdkit-pypi xgboost matplotlib joblib openpyxl
```

## Data Preparation

Place the following Excel files in the same directory as the scripts:

- `newdata_smiles_beta_processed1210.xlsx` (for β prediction)
- `newdata_smiles_b-a_1210.xlsx` (for β-α prediction)

Required columns in the Excel files:

- `[cation]`: SMILES of the cation
- `[anion]`: SMILES of the anion
- `Temperature`
- Target column: `β` or `β-α`

## Usage

### β Prediction

```bash
python predict_beta.py
```

### β-α Prediction

```bash
python predict_beta_alpha.py
```

## Outputs

After running the scripts, the following files will be generated in the current directory:

### Results

- `beta_groupkfold.xlsx` / `beta_alpha_groupkfold.xlsx`  
  Cross-validation performance (MSE, R²) for all models and folds

### Plot Data

- `scatter_plot_data_beta_groupkfold.xlsx` / `scatter_plot_data_beta_alpha_groupkfold.xlsx`  
  True vs predicted values for training and test sets (used for scatter plots)

### Model Weights

Models are saved in the `models/` directory:

- `{ModelName}_fold_{n}.joblib` (from cross-validation loop)
- `RandomForest_analysis_fold_{n}.joblib` (from the analysis section)

Example of loading a saved model:

```python
from joblib import load
model = load('models/Random_Forest_fold_1.joblib')
```

## Notes

- GroupKFold ensures that the same ion pair does not appear in both training and test sets within a fold.
- The second cell of each script retrains Random Forest models for generating scatter and residual plots.
- All paths are relative to the current working directory.
```
