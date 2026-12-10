# %%
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler
import numpy as np
import matplotlib.pyplot as plt
from xgboost import XGBRegressor
from sklearn.tree import DecisionTreeRegressor
from joblib import dump
import os

file_path = 'data_smiles.xlsx'
df = pd.read_excel(file_path)

df['pair'] = df['[cation]'] + '_' + df['[anion]']

def get_molecular_features(smiles, radius=2, n_bits=1024):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.zeros(n_bits)
    features = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
    return np.array(features)

anion_features = df['[anion]'].apply(lambda x: get_molecular_features(x))
cation_features = df['[cation]'].apply(lambda x: get_molecular_features(x))

anion_features_df = pd.DataFrame(anion_features.tolist(),
                                 columns=[f'anion_desc_{i}' for i in range(anion_features[0].shape[0])])
cation_features_df = pd.DataFrame(cation_features.tolist(),
                                  columns=[f'cation_desc_{i}' for i in range(cation_features[0].shape[0])])

features_df = pd.concat([anion_features_df, cation_features_df, df[['Temperature']]], axis=1)
features_df = features_df.dropna()

X = features_df
y = df.loc[features_df.index, 'β']

groups = df.loc[features_df.index, 'pair']

print("Total records:", len(df))
print("Unique cations:", df['[cation]'].nunique())
print("Unique anions:", df['[anion]'].nunique())
print("Unique ion pairs:", df['pair'].nunique())
print("Feature matrix shape:", X.shape)

models = {
    'Random Forest': RandomForestRegressor(n_estimators=150, random_state=41),
    'SVR': SVR(),
    'Decision Tree': DecisionTreeRegressor(random_state=325),
    'GBT': GradientBoostingRegressor(n_estimators=100, random_state=325),
    'XGBR': XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=325)
}

gkf = GroupKFold(n_splits=5)

results = []
output_file = 'beta.xlsx'

os.makedirs('models', exist_ok=True)

for fold, (train_index, test_index) in enumerate(gkf.split(X, y, groups=groups)):
    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = y.iloc[train_index], y.iloc[test_index]

    train_pairs = set(groups.iloc[train_index])
    test_pairs = set(groups.iloc[test_index])
    print(f"Fold {fold+1}: Train pairs={len(train_pairs)}, Test pairs={len(test_pairs)}, Overlap={len(train_pairs & test_pairs)}")

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        results.append({
            'Model': name,
            'Fold': fold + 1,
            'MSE': mse,
            'R2': r2
        })
        print(f'Fold {fold + 1}, {name} performance (MSE, R2): {mse:.4f}, {r2:.4f}')

        model_filename = f"models/{name.replace(' ', '_')}_fold_{fold+1}.joblib"
        dump(model, model_filename)
        print(f"Model saved: {model_filename}")

results_df = pd.DataFrame(results)
results_df.to_excel(output_file, index=False)
print("\nResults saved to:", output_file)

# %%
y_true_train_all = []
y_pred_train_all = []
y_true_test_all = []
y_pred_test_all = []

for fold, (train_index, test_index) in enumerate(gkf.split(X, y, groups=groups)):
    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = y.iloc[train_index], y.iloc[test_index]

    model = RandomForestRegressor(n_estimators=150, random_state=151)
    model.fit(X_train, y_train)

    rf_model_filename = f"models/RandomForest_analysis_fold_{fold+1}.joblib"
    dump(model, rf_model_filename)
    print(f"Analysis model saved: {rf_model_filename}")

    y_train_pred = model.predict(X_train)
    y_true_train_all.extend(y_train)
    y_pred_train_all.extend(y_train_pred)

    y_test_pred = model.predict(X_test)
    y_true_test_all.extend(y_test)
    y_pred_test_all.extend(y_test_pred)

y_true_train_all = np.array(y_true_train_all)
y_pred_train_all = np.array(y_pred_train_all)
y_true_test_all = np.array(y_true_test_all)
y_pred_test_all = np.array(y_pred_test_all)

plot_data_file = 'scatter_plot_data_beta.xlsx'

train_plot_df = pd.DataFrame({
    'True_β': y_true_train_all,
    'Predicted_β': y_pred_train_all
})
test_plot_df = pd.DataFrame({
    'True_β': y_true_test_all,
    'Predicted_β': y_pred_test_all
})

with pd.ExcelWriter(plot_data_file) as writer:
    train_plot_df.to_excel(writer, sheet_name='Train', index=False)
    test_plot_df.to_excel(writer, sheet_name='Test', index=False)

print("Plot data saved to:", plot_data_file)

plt.figure(figsize=(8, 6))
plt.scatter(y_true_train_all, y_pred_train_all, color='blue', alpha=0.6)
plt.xlabel('True β')
plt.ylabel('Predicted β')
plt.title('Scatter Plot of True vs Predicted β (Train - GroupKFold)')
plt.plot([min(y_true_train_all), max(y_true_train_all)],
         [min(y_true_train_all), max(y_true_train_all)],
         color='red', linestyle='--')
plt.show()

plt.figure(figsize=(8, 6))
plt.scatter(y_true_test_all, y_pred_test_all, color='red', alpha=0.6)
plt.xlabel('True β')
plt.ylabel('Predicted β')
plt.title('Scatter Plot of True vs Predicted β (Test - GroupKFold)')
plt.plot([min(y_true_test_all), max(y_true_test_all)],
         [min(y_true_test_all), max(y_true_test_all)],
         color='red', linestyle='--')
plt.show()

plt.figure(figsize=(8, 6))
plt.scatter(y_true_train_all, y_pred_train_all, color='blue', alpha=0.6, label='Train')
plt.scatter(y_true_test_all, y_pred_test_all, color='red', alpha=0.6, label='Test')
plt.xlabel('True β')
plt.ylabel('Predicted β')
plt.title('Scatter Plot of True vs Predicted β (Train & Test - GroupKFold)')
plt.plot([min(y_true_train_all.min(), y_true_test_all.min()),
          max(y_true_train_all.max(), y_true_test_all.max())],
         [min(y_true_train_all.min(), y_true_test_all.min()),
          max(y_true_train_all.max(), y_true_test_all.max())],
         color='red', linestyle='--', label='Reference Line')
plt.legend()
plt.show()

mse_train = mean_squared_error(y_true_train_all, y_pred_train_all)
r2_train = r2_score(y_true_train_all, y_pred_train_all)
mse_test = mean_squared_error(y_true_test_all, y_pred_test_all)
r2_test = r2_score(y_true_test_all, y_pred_test_all)

print(f"Training Set Performance (GroupKFold): MSE = {mse_train:.4f}, R² = {r2_train:.4f}")
print(f"Testing Set Performance (GroupKFold): MSE = {mse_test:.4f}, R² = {r2_test:.4f}")

plt.figure(figsize=(8, 6))
train_residuals = y_true_train_all - y_pred_train_all
test_residuals = y_true_test_all - y_pred_test_all

plt.scatter(y_true_train_all, train_residuals, color='blue', alpha=0.6, label='Train Residuals')
plt.scatter(y_true_test_all, test_residuals, color='red', alpha=0.6, label='Test Residuals')
plt.axhline(y=0, color='black', linestyle='--', linewidth=1)
plt.xlabel('True β')
plt.ylabel('Residuals')
plt.title('Residuals Plot (Train & Test - GroupKFold)')
plt.legend()
plt.show()
