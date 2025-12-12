import os
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from PIL import Image, UnidentifiedImageError
import open_clip
from tqdm import tqdm

# Configuration
BATCH_SIZE = 1024
NUM_WORKERS = 16
IMAGE_FOLDER = "downloaded_images"
CSV_PATH = "train.csv"
OUTPUT_DIR = "image_embeddings"

# Dataset definition
class ImageDataset(Dataset):
    def __init__(self, df, image_folder, preprocess):
        self.sample_ids = df['sample_id'].tolist()
        self.image_folder = image_folder
        self.preprocess = preprocess

    def __len__(self):
        return len(self.sample_ids)

    def __getitem__(self, idx):
        sample_id = self.sample_ids[idx]
        image_path = os.path.join(self.image_folder, f"{sample_id}.jpg")
        try:
            image = Image.open(image_path).convert("RGB")
            image_tensor = self.preprocess(image)
        except (FileNotFoundError, UnidentifiedImageError, OSError):
            image_tensor = torch.zeros((3, 224, 224))
        return image_tensor, sample_id

if __name__ == "__main__":
    print("Loading OpenCLIP ViT model...")
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms(
        'ViT-B-32',
        pretrained='laion2b_s34b_b79k'
    )
    model.to(DEVICE)
    model.eval()
    print(f"Model loaded on {DEVICE}.")

    print(f"Loading data from {CSV_PATH}...")
    df = pd.read_csv(CSV_PATH)

    dataset = ImageDataset(df, IMAGE_FOLDER, preprocess)
    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    all_embeddings = []
    all_ids = []

    print(f"Processing {len(dataset)} images in batches of {BATCH_SIZE}...")

    with torch.no_grad():
        for images, sample_ids in tqdm(dataloader):
            images = images.to(DEVICE, non_blocking=True)
            with torch.cuda.amp.autocast():
                batch_embeddings = model.encode_image(images)
                batch_embeddings /= batch_embeddings.norm(dim=-1, keepdim=True)

            all_embeddings.append(batch_embeddings.cpu().numpy())
            all_ids.extend(sample_ids)

    # Save embeddings
    final_embeddings = np.vstack(all_embeddings)
    final_ids = np.array(all_ids)

    print("Finished processing.")
    print(f"Final embeddings shape: {final_embeddings.shape}")
    print(f"Final IDs shape: {final_ids.shape}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    embeddings_path = os.path.join(OUTPUT_DIR, "image_embeddings.npy")
    ids_path = os.path.join(OUTPUT_DIR, "image_sample_ids.npy")

    np.save(embeddings_path, final_embeddings)
    np.save(ids_path, final_ids)

    print(f"Embeddings saved to: {embeddings_path}")
    print(f"Sample IDs saved to: {ids_path}")
    print("All done.")
