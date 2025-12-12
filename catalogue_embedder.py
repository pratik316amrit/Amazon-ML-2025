import pandas as pd
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
import os

# Configuration
class Config:
    EMBEDDER_MODEL = "BAAI/bge-m3"
    INPUT_CSV = "train_cleaned_full.csv"
    OUTPUT_DIR = "embeddings"
    BATCH_SIZE = 32
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Prepare text for embedding
def create_text_for_embedding(row):
    parts = []

    if pd.notna(row.get('brand')) and row['brand'] != 'NA':
        parts.append(f"Brand: {row['brand']}")
    if pd.notna(row.get('item_name')) and row['item_name'] != 'NA':
        parts.append(f"Product: {row['item_name']}")
    if pd.notna(row.get('clean_text')) and row['clean_text'] != 'NA':
        parts.append(f"{row['clean_text']}")

    if pd.notna(row.get('pack_qty')):
        pack = int(row['pack_qty'])
        if pack > 1:
            if pack >= 12:
                parts.append(f"Bulk pack of {pack} items")
            elif pack >= 6:
                parts.append(f"Family pack of {pack} items")
            else:
                parts.append(f"Multi-pack of {pack} items")
        else:
            parts.append("Single unit")

    if pd.notna(row.get('normalized_weight')) and row['normalized_weight'] not in ['NA', 0]:
        parts.append(f"Net weight: {row['normalized_weight']} kg")
    if pd.notna(row.get('total_weight')) and row['total_weight'] not in ['NA', 0]:
        parts.append(f"Total weight: {row['total_weight']} kg")
    if pd.notna(row.get('weight_val')) and row['weight_val'] != 'NA':
        unit = row.get('weight_unit', '')
        parts.append(f"Size: {row['weight_val']} {unit}")

    if pd.notna(row.get('normalized_value')) and row['normalized_value'] not in ['NA', 0]:
        parts.append(f"Volume: {row['normalized_value']} liters")
    if pd.notna(row.get('value_num')) and row['value_num'] != 'NA':
        unit = row.get('value_unit', '')
        parts.append(f"Contains: {row['value_num']} {unit}")

    return " | ".join(parts)

# Main processing
def main():
    print("="*60)
    print("TEXT EMBEDDING GENERATION (BAAI/bge-m3)")
    print("="*60)

    config = Config()
    print(f"\nDevice: {config.DEVICE}")
    if config.DEVICE == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    os.makedirs(config.OUTPUT_DIR, exist_ok=True)

    print(f"\nLoading {config.INPUT_CSV}...")
    df = pd.read_csv(config.INPUT_CSV)
    print(f"Loaded {len(df):,} rows")

    texts = df.apply(create_text_for_embedding, axis=1).tolist()
    print(f"Prepared {len(texts)} texts")
    print(f"Sample text: {texts[0][:200]}...")

    print(f"\nLoading {config.EMBEDDER_MODEL}...")
    model = SentenceTransformer(config.EMBEDDER_MODEL, device=config.DEVICE)
    print("Model loaded successfully.")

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

    sample_ids = df['sample_id'].values
    sample_id_path = os.path.join(config.OUTPUT_DIR, "bge_sample_ids.npy")
    np.save(sample_id_path, sample_ids)
    print(f"Saved sample IDs to {sample_id_path}")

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

    print("\nText embedding generation complete.")
    print(f"Output files in '{config.OUTPUT_DIR}/':")
    print(f" - bge_embeddings.npy ({embedding_dim} dims)")
    print(f" - bge_sample_ids.npy")
    print(f" - metadata.txt")

if __name__ == "__main__":
    main()
