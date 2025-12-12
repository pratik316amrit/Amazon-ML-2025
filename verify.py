import pandas as pd
import os

def verify_downloads(csv_path="train.csv", image_folder="downloaded_images"):
    # Load CSV and get all sample IDs with image links
    df = pd.read_csv(csv_path)
    df_filtered = df.dropna(subset=["image_link"])
    csv_ids = set(str(sid) for sid in df_filtered["sample_id"].tolist())

    # List downloaded image files
    downloaded_files = [f for f in os.listdir(image_folder) if f.endswith(".jpg")]
    downloaded_ids = set(os.path.splitext(f)[0] for f in downloaded_files)

    # Compare CSV IDs with downloaded IDs
    missing_ids = csv_ids - downloaded_ids
    extra_ids = downloaded_ids - csv_ids

    print(f"CSV has {len(csv_ids)} image entries.")
    print(f"Folder contains {len(downloaded_ids)} .jpg files.")

    if not missing_ids and not extra_ids:
        print("All images are correctly downloaded and matched with CSV entries.")
    else:
        if missing_ids:
            print(f"Missing {len(missing_ids)} images.")
            with open("missing_images.txt", "w") as f:
                for mid in sorted(missing_ids):
                    f.write(f"{mid}\n")
            print("Missing IDs saved in 'missing_images.txt'.")

        if extra_ids:
            print(f"{len(extra_ids)} extra images found.")
            with open("extra_images.txt", "w") as f:
                for eid in sorted(extra_ids):
                    f.write(f"{eid}\n")
            print("Extra IDs saved in 'extra_images.txt'.")

    print("Verification complete.")

if __name__ == "__main__":
    verify_downloads()
