import numpy as np
import pandas as pd
import lightgbm as lgb
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import warnings
import os
import joblib

warnings.filterwarnings('ignore')

# Configuration
DATA_DIR = "final_data"
EPOCHS = 20
BATCH_SIZE = 128
LEARNING_RATE = 0.001
SAVED_MODEL_DIR = "saved_models"

# SMAPE metric
def smape(y_true, y_pred):
    numerator = np.abs(y_pred - y_true)
    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2
    return np.mean(numerator / (denominator + 1e-8)) * 100

def lgb_smape_metric(preds, train_data):
    labels = train_data.get_label()
    preds_orig = np.expm1(preds)
    labels_orig = np.expm1(labels)
    smape_score = smape(labels_orig, preds_orig)
    return 'smape', smape_score, False

# MLP model
class PricePredictorMLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 512), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 1)
        )
    def forward(self, x):
        return self.network(x)

if __name__ == "__main__":
    print("="*60)
    print("Training Model Ensemble (with Resume Capability)")
    print("="*60)
    os.makedirs(SAVED_MODEL_DIR, exist_ok=True)

    # Load data
    print(f"Loading data from '{DATA_DIR}'...")
    X = np.load(os.path.join(DATA_DIR, "X_combined.npy"))
    y = np.load(os.path.join(DATA_DIR, "y_prices.npy"))
    y_log = np.log1p(y)
    X_train, X_val, y_train, y_val = train_test_split(X, y_log, test_size=0.2, random_state=42)

    # Preprocess data
    scaler_path = os.path.join(SAVED_MODEL_DIR, 'scaler.pkl')
    if os.path.exists(scaler_path):
        print("Loading existing feature scaler...")
        scaler = joblib.load(scaler_path)
        X_train_scaled = scaler.transform(X_train)
        X_val_scaled = scaler.transform(X_val)
    else:
        print("Creating and fitting a new feature scaler...")
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)
    print(f"Data split: {len(X_train)} training samples, {len(X_val)} validation samples.")

    # Train LightGBM
    print("-"*60)
    print("Training LightGBM Model...")
    lgb_model_path = os.path.join(SAVED_MODEL_DIR, 'lightgbm_model.txt')
    lgb_init_model = None
    if os.path.exists(lgb_model_path):
        print(f"Resuming training from saved model: {lgb_model_path}")
        lgb_init_model = lgb.Booster(model_file=lgb_model_path)
    else:
        print("Starting LightGBM training from scratch.")

    lgb_train = lgb.Dataset(X_train, y_train)
    lgb_val = lgb.Dataset(X_val, y_val, reference=lgb_train)
    params = {
        'objective': 'regression_l1', 'n_estimators': 2000, 'learning_rate': 0.01,
        'feature_fraction': 0.8, 'bagging_fraction': 0.8, 'bagging_freq': 1,
        'verbose': -1, 'n_jobs': -1, 'seed': 42, 'metric': 'None'
    }
    lgb_model = lgb.train(
        params, lgb_train, valid_sets=[lgb_val],
        init_model=lgb_init_model,
        callbacks=[lgb.early_stopping(100, verbose=True), lgb.log_evaluation(period=100)],
        feval=lgb_smape_metric
    )

    # Train MLP
    print("-"*60)
    print("Training MLP Model (PyTorch)...")
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"MLP will train on: {DEVICE.upper()}")

    mlp_model_path = os.path.join(SAVED_MODEL_DIR, 'mlp_model.pth')
    mlp_model = PricePredictorMLP(input_dim=X.shape[1])
    if os.path.exists(mlp_model_path):
        print(f"Resuming training from saved model: {mlp_model_path}")
        mlp_model.load_state_dict(torch.load(mlp_model_path))
    else:
        print("Starting MLP training from scratch.")
    mlp_model.to(DEVICE)

    train_dataset = TensorDataset(torch.tensor(X_train_scaled, dtype=torch.float32), torch.tensor(y_train, dtype=torch.float32).view(-1,1))
    val_dataset = TensorDataset(torch.tensor(X_val_scaled, dtype=torch.float32), torch.tensor(y_val, dtype=torch.float32).view(-1,1))
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(mlp_model.parameters(), lr=LEARNING_RATE)

    for epoch in range(EPOCHS):
        mlp_model.train()
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
            optimizer.zero_grad()
            outputs = mlp_model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()

        mlp_model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                outputs = mlp_model(X_batch.to(DEVICE)).cpu().numpy()
                all_preds.append(outputs)
                all_labels.append(y_batch.numpy())
        val_preds_orig = np.expm1(np.vstack(all_preds).flatten())
        val_labels_orig = np.expm1(np.vstack(all_labels).flatten())
        smape_score = smape(val_labels_orig, val_preds_orig)
        print(f"Epoch {epoch+1}/{EPOCHS}, Validation SMAPE: {smape_score:.4f}%")

    # Evaluate ensemble
    print("="*60)
    print("Evaluating Final Ensemble Performance")
    lgb_preds_log = lgb_model.predict(X_val, num_iteration=lgb_model.best_iteration)
    mlp_model.eval()
    with torch.no_grad():
        mlp_preds_log = mlp_model(torch.tensor(X_val_scaled, dtype=torch.float32).to(DEVICE)).cpu().numpy().flatten()
    ensemble_preds_log = 0.5 * lgb_preds_log + 0.5 * mlp_preds_log
    y_val_orig = np.expm1(y_val)
    ensemble_preds_orig = np.expm1(ensemble_preds_log)
    final_smape = smape(y_val_orig, ensemble_preds_orig)
    print(f"Final Ensemble SMAPE on Validation Set: {final_smape:.4f}%")

    # Save models and scaler
    print("="*60)
    print(f"Saving models and scaler to '{SAVED_MODEL_DIR}'...")
    lgb_model.save_model(os.path.join(SAVED_MODEL_DIR, 'lightgbm_model.txt'))
    torch.save(mlp_model.state_dict(), os.path.join(SAVED_MODEL_DIR, 'mlp_model.pth'))
    joblib.dump(scaler, os.path.join(SAVED_MODEL_DIR, 'scaler.pkl'))
    print("Models and scaler saved successfully.")
