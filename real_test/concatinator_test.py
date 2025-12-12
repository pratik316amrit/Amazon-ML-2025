import numpy as np
import pandas as pd
import os

# -------------------------
# Configuration
# -------------------------
TEXT_EMBEDDINGS_PATH = os.path.join("embeddings_test", "bge_embeddings.npy")
TEXT_IDS_PATH = os.path.join("embeddings_test", "bge_sample_ids.npy")
IMAGE_EMBEDDINGS_PATH = os.path.join("image_embeddings_test", "image_embeddings.npy")
IMAGE_IDS_PATH = os.path.join("image_embeddings_test", "image_sample_ids.npy")
TEST_CSV_PATH = "test.csv"
OUTPUT_DIR = "final_data_test"

# -------------------------
# Main Execution
# -------------------------
if __name__ == "__main__":
    print("="*60)
    print("Combining Text and Image Features for TEST Set")
    print("="*60)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # --- 1. Load embeddings ---
    print("Loading test embedding files...")
    text_embeddings = np.load(TEXT_EMBEDDINGS_PATH)
    text_ids = np.load(TEXT_IDS_PATH)
    image_embeddings = np.load(IMAGE_EMBEDDINGS_PATH)
    image_ids = np.load(IMAGE_IDS_PATH)

    # --- 2. Convert to DataFrames ---
    df_text = pd.DataFrame(text_embeddings)
    df_text['sample_id'] = text_ids
    df_image = pd.DataFrame(image_embeddings)
    df_image['sample_id'] = image_ids

    # --- 3. Merge text and image features ---
    print("Merging text and image features...")
    df_features = pd.merge(df_text, df_image, on='sample_id', how='inner')

    # --- 4. Align with original test.csv order ---
    print(f"Aligning features with {TEST_CSV_PATH} order...")
    df_test_order = pd.read_csv(TEST_CSV_PATH, usecols=['sample_id'])
    df_final = pd.merge(df_test_order, df_features, on='sample_id', how='left')
    df_final.fillna(0, inplace=True)

    print(f"Combination complete. Shape: {df_final.shape}")

    # --- 5. Separate features and IDs ---
    test_ids = df_final['sample_id'].values
    X_test = df_final.drop(['sample_id'], axis=1).values
    print(f"Feature matrix (X_test) shape: {X_test.shape}")
    print(f"ID vector shape: {test_ids.shape}")

    # --- 6. Save arrays ---
    np.save(os.path.join(OUTPUT_DIR, "X_test_combined.npy"), X_test)
    np.save(os.path.join(OUTPUT_DIR, "test_sample_ids.npy"), test_ids)

    print(f"Test data saved in '{OUTPUT_DIR}/'")
    print(f"   - Features: X_test_combined.npy")
    print(f"   - IDs: test_sample_ids.npy")
