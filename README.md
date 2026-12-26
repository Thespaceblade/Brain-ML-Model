<a href="https://thespaceblade-brain-ml-model-app-vsuvam.streamlit.app">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset=".github/images/cover.jpg">
    <source type="image/avif" srcset=".github/images/cover.avif">
    <img src=".github/images/cover.webp" width="100%" alt="Brain Tumor Classifier: sorts brain MRI scans with ResNet50 and EfficientNet">
  </picture>
</a>

<p align="center">A deep learning model that sorts brain MRI scans, built on ResNet50 and EfficientNet.</p>

<p align="center">
  <a href="https://thespaceblade-brain-ml-model-app-vsuvam.streamlit.app"><b>Try the app</b></a>
</p>

<a href="https://thespaceblade-brain-ml-model-app-vsuvam.streamlit.app"><img src=".github/images/app.jpg" width="100%" alt="Brain Tumor Classifier"></a>

A learning project, not a medical device. The app sleeps when idle, so the first visit can take a minute to wake.

## Features

- **Transfer Learning**: Pre-trained ImageNet weights for better performance
- **Multiple Architectures**: Support for ResNet50 and EfficientNet variants
- **Data Augmentation**: Albumentations for robust training
- **Interactive Web Interface**: Streamlit-based UI for real-time predictions
- **Model Checkpointing**: Automatic saving of best models during training
- **Early Stopping**: Prevents overfitting
- **Batch Processing**: Support for processing multiple images at once
- **Comprehensive Metrics**: Accuracy, Precision, Recall, F1-score tracking

## Requirements

- Python 3.8+
- PyTorch 2.0+
- See `requirements.txt` for full dependencies

## Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Thespaceblade/Brain-ML-Model.git
cd Brain-ML-Model
```

### 2. Install Dependencies

For the Streamlit app / inference (also what Streamlit Cloud installs):

```bash
pip install -r requirements.txt
```

For local training, evaluation, notebooks, and dataset download:

```bash
pip install -r requirements-train.txt
```

### 3. Prepare Dataset

The model uses the [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) from Kaggle. The dataset is automatically downloaded and prepared using the provided script.

#### Option A: Automatic Download (Recommended)

```bash
python -c "import kagglehub; path = kagglehub.dataset_download('masoudnickparvar/brain-tumor-mri-dataset'); print(f'Dataset downloaded to: {path}')"
```

Then prepare the data:

```bash
python scripts/prepare_kaggle_data.py --kaggle_path ~/.cache/kagglehub/datasets/masoudnickparvar/brain-tumor-mri-dataset/versions/1 --output_dir data
```

#### Option B: Manual Download

1. Download the dataset from Kaggle
2. Extract it to a directory
3. Run the preparation script:

```bash
python scripts/prepare_kaggle_data.py --kaggle_path /path/to/dataset --output_dir data
```

The script will:
- Map tumor classes (glioma, meningioma, pituitary) → "bleeding"
- Map "notumor" → "no_bleeding"
- Split Training data into train/val (70/15)
- Use Testing data as test set

The folders are still called `bleeding` (tumor) and `no_bleeding` (no tumor) from the project's original name. The data contains no bleeding scans.

**Expected Data Structure:**
```
data/
├── train/
│   ├── bleeding/
│   └── no_bleeding/
├── val/
│   ├── bleeding/
│   └── no_bleeding/
└── test/
    ├── bleeding/
    └── no_bleeding/
```

## Usage

### Training

Train the model with default settings:

```bash
python scripts/train.py --data_dir data --epochs 50 --batch_size 32
```

**Training Options:**
- `--data_dir`: Path to data directory (default: `data`)
- `--epochs`: Number of training epochs (default: `50`)
- `--batch_size`: Batch size (default: `32`)
- `--model`: Model architecture - `resnet50`, `efficientnet_b0`, `efficientnet_b1` (default: `resnet50`)
- `--learning_rate`: Learning rate (default: `0.001`)
- `--optimizer`: Optimizer - `adam`, `sgd` (default: `adam`)
- `--img_size`: Image size (default: `224`)
- `--use_albumentations`: Use Albumentations for augmentation (default: `True`)

**Example:**
```bash
python scripts/train.py \
    --data_dir data \
    --epochs 100 \
    --batch_size 16 \
    --model resnet50 \
    --learning_rate 0.0001 \
    --img_size 224
```

### Evaluation

Evaluate a trained model:

```bash
python evaluate.py --model_path models/best_model_infer.pth --data_dir data
```

### Prediction on Single Image

```bash
python scripts/predict.py --model_path models/best_model_infer.pth --image_path path/to/image.jpg
```

### Web Interface

Launch the interactive Streamlit web interface:

```bash
# Ensure Git LFS model weights are present first
git lfs pull
streamlit run app.py
```

Then open your browser to `http://localhost:8501`

**Streamlit Cloud notes:**
- In the Streamlit dashboard: **⋮ → Settings → Python version → 3.11 or 3.12** (required for PyTorch; Cloud ignores `runtime.txt`)
- Prefer `models/best_model_infer.pth` (inference-only, ~99MB) over the full training checkpoint (~295MB) to avoid out-of-memory crashes on the free tier
- The app does **not** auto-load the model on startup for the same reason — click **Load Model** in the sidebar
- Demo images live in `samples/` so **Use Test Image** works without downloading the full dataset
- If the model file is only a Git LFS pointer, set `MODEL_URL` in Streamlit secrets to a direct download URL
- After dependency changes, use **Manage app → Reboot** so Cloud reinstalls packages

**Web Interface Features:**
- Upload single or multiple images
- Real-time predictions with confidence scores
- Visual probability charts
- Model information and statistics
- Batch processing support

## Model Architecture

The model uses transfer learning with the following architectures:

### ResNet50
- Pre-trained on ImageNet
- Custom classifier head with dropout layers
- Binary classification output (tumor / no tumor)

### EfficientNet
- Support for EfficientNet-B0, B1, B2 variants
- Pre-trained ImageNet weights
- Optimized for efficiency and accuracy

**Model Specifications:**
- Input Size: 224x224 pixels (configurable)
- Output: 2 classes (tumor, no tumor)
- Normalization: ImageNet statistics (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

## Project Structure

```
Brain-ML-Model/
├── app.py                      # Streamlit web interface
├── setup_model.py              # Model setup utilities
├── evaluate.py                 # Model evaluation script
├── requirements.txt            # Python dependencies
├── README.md                   # This file
├── scripts/
│   ├── train.py               # Training script
│   ├── predict.py              # Single image prediction
│   ├── prepare_kaggle_data.py # Dataset preparation
│   ├── download_dataset.py    # Dataset download utility
│   ├── split_data.py          # Data splitting utility
│   └── preprocess_data.py     # Data preprocessing
├── src/
│   ├── model.py               # Model definitions
│   ├── data_loader.py         # Data loading and transforms
│   └── utils.py               # Utility functions
├── models/                     # Saved model checkpoints
│   ├── best_model_infer.pth   # Weights the app uses
│   ├── best_model.pth         # Previous app model (1 epoch)
│   └── research/              # Current model, full training checkpoint
├── logs/                       # Training logs and plots
└── data/                       # Dataset (not in repo)
    ├── train/
    ├── val/
    └── test/
```

## Model Performance

The repo holds two ResNet50 models. Both were re-evaluated in December 2026 on version 1 of the dataset, the version they were trained on.

| | Current app model | Previous app model |
|---|---|---|
| **File** | `models/best_model_infer.pth` | `models/best_model.pth` |
| **Trained for** | 48 epochs | 1 epoch |
| **Accuracy on 777 unseen images** | **99.5%** | **96.4%** |
| Precision | 99.7% | 96.4% |
| Recall | 99.7% | 99.0% |
| Specificity | 98.9% | 88.2% |
| **Originally reported test accuracy** | 99.6% (921 of 925) | 90.9% (1,192 of 1,311) |

The current model is the research model: `best_model_infer.pth` holds the same weights as `models/research/resnet50_research_best.pth` without the training state. The hosted app resizes images slightly differently from the training code, and scores 99.4% on the same 777 images.

The two original scores used different test sets, so they can't be compared with each other. The 777 images can: they come from the 15% of the Training folder that `prepare_kaggle_data.py` leaves out, minus any exact copy of an image in the training pool.

### Duplicate images in the dataset

The dataset repeats itself: 726 of its 7,023 images belong to a group of exact copies, and more are the same scan with different contrast. The research run pooled every image before splitting at random, so an estimated 26% of its test images had a copy or near copy in its training set.

Removing near copies as well leaves 617 unseen images, where the research model still scores 99.4% and the previous app model 97.6%. Only 32 of those show no tumor, so that set says little about false alarms. The dataset has no patient IDs, so different scans of one patient could still appear on both sides, and none of this shows how either model does on scans from another hospital.

## Configuration

### Image Requirements

- **Formats**: PNG, JPG/JPEG, BMP, TIFF
- **Size**: Any size (automatically resized to 224x224)
- **Color**: RGB (grayscale converted automatically)
- **Content**: Brain MRI scans

### Training Configuration

Key hyperparameters can be adjusted in `scripts/train.py`:
- Learning rate scheduling (ReduceLROnPlateau or StepLR)
- Early stopping patience
- Weight decay
- Dropout rates

## Deployment

### Streamlit Cloud

The app can be deployed to Streamlit Cloud. See deployment documentation for details.

**Requirements:**
- Model file uploaded to cloud storage
- Streamlit Cloud account
- Repository connected to Streamlit Cloud

### Local Deployment

1. Ensure all dependencies are installed
2. Download or train a model
3. Run `streamlit run app.py`
4. Access via `http://localhost:8501`

## Notes

- The model only detects tumors. It was not trained on bleeding, strokes or CT scans
- For production use, ensure proper medical validation and regulatory compliance
- Model performance depends on image quality and similarity to training data
- Large model files are stored using Git LFS

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is open source and available for educational and research purposes.

## Acknowledgments

- Dataset: [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) by Masoud Nickparvar
- PyTorch and torchvision for deep learning framework
- Streamlit for web interface
- Albumentations for data augmentation
