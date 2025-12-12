import pandas as pd
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
import os

# -------------------------
# Configuration
# -------------------------
class Config:
    # Model name for the specialized embedder
    EMBEDDER_MODEL = "BAAI/bge-m3"

    # File paths
    INPUT_CSV = "test_cleaned_full.csv"
    OUTPUT_DIR = "embeddings_test"

    # Processing parameters
    BATCH_SIZE = 32
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# -------------------------
# Helper Function
# -------------------------
def create_text_for_embedding(row):
    """
    Combine relevant fields into a single text for embedding.
    Excludes price and price_per_unit (target variables).
    """
    parts = []

    # Brand and item name
    if pd.notna(row.get('brand')) and row['brand'] != 'NA':
        parts.append(f"Brand: {row['brand']}")
    if pd.notna(row.get('item_name')) and row['item_name'] != 'NA':
        parts.append(f"Product: {row['item_name']}")

    # Clean text
    if pd.notna(row.get('clean_text')) and row['clean_text'] != 'NA':
        parts.append(f"{row['clean_text']}")

    # Pack quantity with descriptive text
    if pd.notna(row.get('pack_qty')) and row['pack_qty'] > 1:
        pack = int(row['pack_qty'])
        if pack >= 12:
            parts.append(f"Bulk pack of {pack} items")
        elif pack >= 6:
            parts.append(f"Family pack of {pack} items")
        else:
            parts.append(f"Multi-pack of {pack} items")
    elif pd.notna(row.get('pack_qty')) and row['pack_qty'] == 1:
        parts.append("Single unit")

    # Weight information
    if pd.notna(row.get('normalized_weight')) and row['normalized_weight'] not in ['NA', 0]:
        parts.append(f"Net weight: {row['normalized_weight']} kg")
    if pd.notna(row.get('total_weight')) and row['total_weight'] not in ['NA', 0]:
        parts.append(f"Total weight: {row['total_weight']} kg")
    if pd.notna(row.get('weight_val')) and row['weight_val'] != 'NA':
        unit = row.get('weight_unit', '')
        parts.append(f"Size: {row['weight_val']} {unit}")

    # Value information
    if pd.notna(row.get('normalized_value')) and row['normalized_value'] not in ['NA', 0]:
        parts.append(f"Volume: {row['normalized_value']} liters")
    if pd.notna(row.get('value_num')) and row['value_num'] != 'NA':
        unit = row.get('value_unit', '')
        parts.append(f"Contains: {row['value_num']} {unit}")

    return " | ".join(parts)

# -------------------------
# Main Processing Function
# -------------------------
def main():
    print("="*60)
    print("TEXT EMBEDDING GENERATION (BAAI/bge-m3)")
    print("="*60)

    config = Config()

    # Check device
    print(f"\nDevice: {config.DEVICE}")
    if config.DEVICE == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Create output directory
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)

    # Load cleaned CSV
    print(f"\nLoading {config.INPUT_CSV}...")
    df = pd.read_csv(config.INPUT_CSV)
    print(f"Loaded {len(df):,} rows")

    # Prepare texts
    print("\nPreparing texts for embedding...")
    texts = df.apply(create_text_for_embedding, axis=1).tolist()
    print(f"Prepared {len(texts)} texts")
    print(f"Sample text: {texts[0][:200]}...")

    # Load the SentenceTransformer model
    print(f"\nLoading {config.EMBEDDER_MODEL}...")
    model = SentenceTransformer(config.EMBEDDER_MODEL, device=config.DEVICE)
    print("Model loaded successfully.")

    # Generate embeddings
    print(f"\nGenerating embeddings (Batch size: {config.BATCH_SIZE})...")
    embeddings = model.encode(
        texts,
        batch_size=config.BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True
    )
    embedding_dim = embeddings.shape[1]
    print(f"Generated embeddings shape: {embeddings.shape}")

    # Save embeddings
    output_path = os.path.join(config.OUTPUT_DIR, "bge_embeddings.npy")
    np.save(output_path, embeddings)
    print(f"Saved embeddings to {output_path}")

    # Save sample_id mapping
    sample_ids = df['sample_id'].values
    sample_id_path = os.path.join(config.OUTPUT_DIR, "bge_sample_ids.npy")
    np.save(sample_id_path, sample_ids)
    print(f"Saved sample IDs to {sample_id_path}")

    # Create metadata file
    metadata = {
        'num_samples': len(df),
        'model': config.EMBEDDER_MODEL,
        'embedding_dim': embedding_dim,
        'device': config.DEVICE
    }
    metadata_path = os.path.join(config.OUTPUT_DIR, "metadata.txt")
    with open(metadata_path, 'w') as f:
        for key, value in metadata.items():
            f.write(f"{key}: {value}\n")

    print("\n" + "="*60)
    print("TEXT EMBEDDING GENERATION COMPLETE")
    print("="*60)
    print(f"\nOutput files in '{config.OUTPUT_DIR}/':")
    print(f"   - bge_embeddings.npy ({embedding_dim} dims)")
    print(f"   - bge_sample_ids.npy")
    print(f"   - metadata.txt")

    print("\nNext steps:")
    print("   1. Generate image embeddings with OpenCLIP")
    print("   2. Concatenate: BGE embeddings + OpenCLIP + structured features")
    print("   3. Use for inference on test data")

    print("\nTest text embeddings ready!")

# -------------------------
# Execute
# -------------------------
if __name__ == "__main__":
    main()
