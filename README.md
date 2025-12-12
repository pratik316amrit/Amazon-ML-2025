# Amazon ML Challenge 2025 - Price Prediction

This repository contains an end-to-end Machine Learning pipeline designed to predict product prices based on multimodal data (catalogue text and images). The solution leverages advanced embedding techniques and an ensemble of Gradient Boosting and Deep Learning models.

## 🚀 Project Overview

The goal is to predict the price of a product given its:
1.  **Catalogue Metadata**: Brand, product name, weight, volume, and other textual descriptions.
2.  **Product Image**: Visual appearance of the product.

### Key Features
-   **Multimodal Learning**: Combines text and image features effectively.
-   **Advanced Embeddings**:
    -   **Text**: `BAAI/bge-m3` (State-of-the-art sentence embeddings).
    -   **Images**: `OpenCLIP` with `ViT-B-32` backbone (pretrained on LAION-2B).
-   ** robust Modeling**: Ensemble of **LightGBM** and a custom **PyTorch MLP** (Multi-Layer Perceptron).
-   **Evaluation Metric**: Symmetric Mean Absolute Percentage Error (SMAPE).

---

## 📂 Repository Structure

```
├── catalogue_embedder.py    # Generates text embeddings from product catalogue
├── image_downloader.py      # Downloads product images from provided links
├── image_embedder.py        # Generates image embeddings using OpenCLIP
├── concatinator.py          # Merges text and image embeddings into a single dataset
├── model.py                 # Trains LightGBM and MLP models, and ensembles them
├── verify.py                # Verifies that all images are downloaded correctly
├── real_test/               # Directory containing scripts for inference on test data
│   ├── real_tester.py       # Main inference script for generating submission
│   └── ... (other test utility scripts)
└── train.csv                # (Input) Training data with catalogue text and image links
```

---

## 🛠️ Installation

Ensure you have Python 3.8+ installed. Install the required dependencies:

```bash
pip install numpy pandas scikit-learn lightgbm torch torchvision torchaudio sentence_transformers open_clip_torch pillow requests tqdm joblib
```

*Note: For GPU acceleration (recommended for embeddings and MLP training), install the appropriate CUDA version of PyTorch.*

---

## 🏃‍♂️ Usage Pipeline

Follow these steps to reproduce the training process:

### 1. Download Images
Download the images from the links provided in `train.csv`.
```bash
python image_downloader.py
```
*This script uses multithreading to speed up downloads and skips already existing files.*

### 2. Verify Downloads (Optional)
Ensure all images were downloaded successfully.
```bash
python verify.py
```

### 3. Generate Embeddings
Generate embeddings for both text and images.
```bash
# Generate Text Embeddings (saved to embeddings/)
python catalogue_embedder.py

# Generate Image Embeddings (saved to image_embeddings/)
python image_embedder.py
```

### 4. Prepare Training Data
Concatenate the text and image embeddings into a unified feature set.
```bash
python concatinator.py
```
*Outputs `X_combined.npy` and `y_prices.npy` to the `final_data/` directory.*

### 5. Train Models
Train the ensemble model (LightGBM + MLP).
```bash
python model.py
```
*This script will:*
- Load the preprocessed data.
- Train a LightGBM regressor.
- Train a PyTorch MLP regressor.
- Evaluate the ensemble on a validation set using SMAPE.
- Save the trained models to `saved_models/`.

---

## 🧠 Model Architecture

The final prediction is a weighted average (50/50) of two distinct models:

1.  **LightGBM**: A powerful gradient boosting framework that excels at structured data regression. It uses the concatenated embedding vector as input.
2.  **MLP (Multi-Layer Perceptron)**: A feedforward neural network meant to capture non-linear relationships in the high-dimensional embedding space.
    -   **Architecture**: Linear(Combined_Dim -> 512) -> ReLU -> Dropout -> Linear(512 -> 256) -> ReLU -> Dropout -> Linear(256 -> 1).

## 🔮 Inference (Test Set)

To generate predictions for the test set, navigate to the `real_test/` directory. The scripts there mirror the training pipeline (download -> embed -> predict) but are adapted for the test dataset structure.

```bash
cd real_test
# (Run the corresponding test scripts, e.g., real_tester.py)
python real_tester.py
```

---

## 📊 Performance

The model uses **SMAPE** as the primary evaluation metric. During training, the script outputs validation SMAPE scores for both individual models and the final ensemble.

```python
def smape(y_true, y_pred):
    numerator = np.abs(y_pred - y_true)
    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2
    return np.mean(numerator / (denominator + 1e-8)) * 100
```
