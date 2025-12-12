import pandas as pd
import os

def verify_downloads(csv_path="test.csv", image_folder="downloaded_images_test"):
    print(f" Verifying downloaded images using {csv_path} ...")

    # Load CSV and extract all sample IDs
    df = pd.read_csv(csv_path)
    df_filtered = df.dropna(subset=["image_link"])
    csv_ids = set(str(sid) for sid in df_filtered["sample_id"].tolist())

    # Check downloaded files
    downloaded_files = [f for f in os.listdir(image_folder) if f.endswith(".jpg")]
    downloaded_ids = set(os.path.splitext(f)[0] for f in downloaded_files)

    # Find missing and extra images
    missing_ids = csv_ids - downloaded_ids
    extra_ids = downloaded_ids - csv_ids

    print(f"\n CSV has {len(csv_ids)} image entries.")
    print(f" Folder contains {len(downloaded_ids)} .jpg files.\n")

    if not missing_ids and not extra_ids:
        print("🎉 All images are correctly downloaded and matched with CSV entries!")
    else:
        if missing_ids:
            print(f" Missing {len(missing_ids)} images (not downloaded yet):")
            print(", ".join(sorted(missing_ids)))

        if extra_ids:
            print(f"ℹ {len(extra_ids)} extra images found (not present in CSV):")
            print(", ".join(sorted(extra_ids)))

    print("\n Verification complete.")

if __name__ == "__main__":
    verify_downloads()
