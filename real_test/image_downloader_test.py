import pandas as pd
import os
import requests
from tqdm import tqdm
from functools import partial
from concurrent.futures import ThreadPoolExecutor

def download_image(data_tuple, savefolder):
    """
    Downloads a single image and saves it as {sample_id}.jpg.
    Skips if the file already exists.
    """
    sample_id, image_link = data_tuple
    
    if not isinstance(image_link, str):
        return

    filename = f"{sample_id}.jpg"
    image_save_path = os.path.join(savefolder, filename)

    # Skip if file already exists (resumable)
    if os.path.exists(image_save_path):
        return

    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
    }

    try:
        response = requests.get(image_link, headers=headers, timeout=10)
        response.raise_for_status()
        with open(image_save_path, 'wb') as f:
            f.write(response.content)
    except requests.exceptions.RequestException:
        pass
    except Exception:
        pass


def download_images_threaded(data_to_process, download_folder):
    """
    Manages the multithreaded download process.
    """
    os.makedirs(download_folder, exist_ok=True)
    download_image_partial = partial(download_image, savefolder=download_folder)

    with ThreadPoolExecutor(max_workers=50) as executor:
        list(tqdm(executor.map(download_image_partial, data_to_process), total=len(data_to_process), desc="Downloading images"))


if __name__ == "__main__":
    csv_path = "test.csv"
    download_folder = "downloaded_images_test"

    print(f" Loading data from {csv_path}...")
    df = pd.read_csv(csv_path)

    # Prepare data
    df_filtered = df.dropna(subset=['image_link'])
    data_to_process = list(zip(df_filtered['sample_id'], df_filtered['image_link']))

    print(f"Found {len(data_to_process)} total images in CSV.")

    #  Identify already downloaded files
    existing_files = {os.path.splitext(f)[0] for f in os.listdir(download_folder) if f.endswith('.jpg')}
    data_to_process = [(sid, link) for sid, link in data_to_process if str(sid) not in existing_files]

    print(f"🧩 Skipping {len(existing_files)} already-downloaded images.")
    print(f"📥 {len(data_to_process)} images left to download.\n")

    # Download missing ones
    if data_to_process:
        download_images_threaded(data_to_process, download_folder)
    else:
        print("✨ All images already downloaded!")

    #  Final safeguard check
    total_files = len([f for f in os.listdir(download_folder) if f.endswith('.jpg')])
    print(f"\n Download complete. Folder contains {total_files}/75000 images.")
    if total_files < 75000:
        print(" Some images are still missing. You can rerun this script safely to resume.")
    else:
        print(" All images successfully downloaded!")
