import numpy as np
import pandas as pd
import os

# Configuration
TEXT_EMBEDDINGS_PATH = os.path.join("embeddings", "bge_embeddings.npy")
TEXT_IDS_PATH = os.path.join("embeddings", "bge_sample_ids.npy")
IMAGE_EMBEDDINGS_PATH = os.path.join("image_embeddings", "image_embeddings.npy")
IMAGE_IDS_PATH = os.path.join("image_embeddings", "image_sample_ids.npy")
TRAIN_CSV_PATH = "train.csv"
OUTPUT_DIR = "final_data"

if __name__ == "__main__":
    print("="*60)
    print("Combining Text and Image Features")
    print("="*60)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Load embeddings and IDs
    print("Loading embedding files...")
    text_embeddings = np.load(TEXT_EMBEDDINGS_PATH)
    text_ids = np.load(TEXT_IDS_PATH)
    image_embeddings = np.load(IMAGE_EMBEDDINGS_PATH)
    image_ids = np.load(IMAGE_IDS_PATH)

    # Convert to DataFrames for merging
    df_text = pd.DataFrame(text_embeddings)
    df_text['sample_id'] = text_ids
    df_image = pd.DataFrame(image_embeddings)
    df_image['sample_id'] = image_ids

    # Merge text and image features
    print("Merging text and image features...")
    df_features = pd.merge(df_text, df_image, on='sample_id', how='inner')

    # Load original training prices
    print(f"Loading prices from {TRAIN_CSV_PATH}...")
    df_train = pd.read_csv(TRAIN_CSV_PATH, usecols=['sample_id', 'price'])

    # Merge features with prices
    print("Merging features with target prices...")
    df_final = pd.merge(df_train, df_features, on='sample_id', how='inner')

    print(f"Data combination complete.")
    print(f"Final combined data shape: {df_final.shape}")

    # Separate features and target
    sample_ids = df_final['sample_id'].values
    y = df_final['price'].values
    X = df_final.drop(['sample_id', 'price'], axis=1).values

    print(f"Shape of feature matrix (X): {X.shape}")
    print(f"Shape of target vector (y): {y.shape}")

    # Save final arrays
    X_path = os.path.join(OUTPUT_DIR, "X_combined.npy")
    y_path = os.path.join(OUTPUT_DIR, "y_prices.npy")
    ids_path = os.path.join(OUTPUT_DIR, "final_sample_ids.npy")

    np.save(X_path, X)
    np.save(y_path, y)
    np.save(ids_path, sample_ids)

    print(f"Final data saved in '{OUTPUT_DIR}' directory.")
    print(f" - Features: {X_path}")
    print(f" - Prices: {y_path}")
