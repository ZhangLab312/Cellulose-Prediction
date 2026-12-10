
# Cellulose Prediction Models (β and β-α)

Machine learning models for predicting cellulose-related parameters (β and β-α) of ionic liquids using Morgan fingerprints and GroupKFold cross-validation.

## Overview

This repository contains two scripts for training and evaluating regression models:

- β prediction: Predicts the β parameter.
- β-α prediction: Predicts the β-α parameter.

Both scripts use the same pipeline:

- Morgan fingerprints (radius=2, 1024 bits) for cations and anions
- Temperature as an additional feature
- GroupKFold (5-fold) grouped by ion pairs to prevent data leakage
- Multiple models: Random Forest, SVR, Decision Tree, Gradient Boosting, XGBoost
- Model weights are saved using `joblib`
- Cross-validation results and plot data are exported to Excel

## Requirements

pip install pandas scikit-learn rdkit-pypi xgboost matplotlib joblib openpyxl


## Data Preparation

Place the following Excel files in the same directory as the scripts:

- `data_smiles.xlsx`

Required columns in the Excel files:

- `[cation]`: SMILES of the cation
- `[anion]`: SMILES of the anion
- `Temperature`
- Target column: `β` or `β-α`


## Outputs

After running the scripts, the following files will be generated in the current directory:

### Results

- `beta.xlsx` / `beta_alpha.xlsx`  
  Cross-validation performance for all models and folds

### Plot Data

- `scatter_plot_data_beta.xlsx` / `scatter_plot_data_beta_alpha.xlsx`  
  True vs predicted values for training and test sets 

### Model Weights

Models are saved in the `models/` directory:

- `{ModelName}_fold_{n}.joblib` (from cross-validation loop)
- `RandomForest_analysis_fold_{n}.joblib` (from the analysis section)

Example of loading a saved model:

```python
from joblib import load
model = load('models/Random_Forest.joblib')
```

## Notes

- GroupKFold ensures that the same ion pair does not appear in both training and test sets within a fold.
- The second cell of each script retrains Random Forest models for generating scatter and residual plots.
- All paths are relative to the current working directory.
```
