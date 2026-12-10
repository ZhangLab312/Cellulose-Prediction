# Cellulose-Prediction

Machine-learning tools for predicting Kamlet-Taft solvent parameters of ionic liquids (ILs), with a focus on parameters relevant to cellulose dissolution.

Ionic liquids are promising green solvents for cellulose processing. The Kamlet-Taft parameters α (hydrogen-bond acidity), β (hydrogen-bond basicity), and π* (polarity/polarizability) characterize solvent behavior and help guide the design of effective cellulose solvents.

This repository contains two main parts:

| Folder   | Description |
|----------|-------------|
| `model/` | Training and evaluation scripts for regression models that predict β and β-α from cation/anion structures and temperature. |
| `system/`| A Flask web application that deploys pre-trained models to predict α, β, and π* interactively. |

## Quick Start

### Prerequisites
- Python 3.8+
- Recommended: a virtual environment

### Common dependencies
```bash
pip install pandas scikit-learn rdkit-pypi xgboost matplotlib joblib openpyxl flask flask-cors
