import numpy as np
import pandas as pd
import lightgbm as lgb
import torch
import torch.nn as nn
import joblib
import os

# -------------------------
# Configuration
# -------------------------
TEST_DATA_DIR = "final_data_test"
SAVED_MODEL_DIR = "saved_models" ## !!!!! Make sure to copy paste the folder to real_test
SUBMISSION_FILE = "submission.csv"

# -------------------------
# Define MLP class
# -------------------------
class PricePredictorMLP(nn.Module):
    def __init__(self, input_dim):
        super(PricePredictorMLP, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1)
        )
    def forward(self, x):
        return self.network(x)

# -------------------------
# Main Execution
# -------------------------
if __name__ == "__main__":
    print("="*60)
    print("Generating Predictions on the Test Set")
    print("="*60)

    # --- 1. Load Preprocessed Test Data ---
    print(f"Loading test data from '{TEST_DATA_DIR}'...")
    try:
        X_test = np.load(os.path.join(TEST_DATA_DIR, "X_test_combined.npy"))
        test_ids = np.load(os.path.join(TEST_DATA_DIR, "test_sample_ids.npy"))
        print(f"Loaded {len(test_ids)} test samples.")
    except FileNotFoundError:
        print(f"Error: Test data not found in '{TEST_DATA_DIR}'. Please run the feature combination script for the test set first.")
        exit()

    # --- 2. Load Saved Models and Scaler ---
    print(f"Loading models and scaler from '{SAVED_MODEL_DIR}'...")
    # LightGBM model
    lgb_model = lgb.Booster(model_file=os.path.join(SAVED_MODEL_DIR, 'lightgbm_model.txt'))

    # Feature scaler
    scaler = joblib.load(os.path.join(SAVED_MODEL_DIR, 'scaler.pkl'))

    # MLP model
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Inference will run on: {DEVICE.upper()}")
    mlp_model = PricePredictorMLP(input_dim=X_test.shape[1])
    mlp_model.load_state_dict(torch.load(os.path.join(SAVED_MODEL_DIR, 'mlp_model.pth')))
    mlp_model.to(DEVICE)
    mlp_model.eval()  # evaluation mode

    # --- 3. Preprocess Test Data ---
    X_test_scaled = scaler.transform(X_test)

    # --- 4. Get Predictions from Both Models ---
    print("Making predictions...")
    # LightGBM predictions
    lgb_preds_log = lgb_model.predict(X_test)

    # MLP predictions
    with torch.no_grad():
        test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32).to(DEVICE)
        mlp_preds_log = mlp_model(test_tensor).cpu().numpy().flatten()

    # --- 5. Create Ensemble Prediction ---
    ensemble_preds_log = 0.5 * lgb_preds_log + 0.5 * mlp_preds_log
    final_predictions = np.expm1(ensemble_preds_log)
    final_predictions[final_predictions < 0] = 0  # safeguard

    # --- 6. Create Submission File ---
    print(f"Creating submission file: {SUBMISSION_FILE}...")
    submission_df = pd.DataFrame({'sample_id': test_ids, 'price': final_predictions})
    submission_df.to_csv(SUBMISSION_FILE, index=False)

    print("Submission file created successfully!")
    print(submission_df.head())
