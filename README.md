# Gender Detection CNN

Minimal TensorFlow project for binary gender classification from face images. The code started as a Colab experiment and has been reorganized into a small repository that is easier to read, run, and publish.

> Note: gender labels in image datasets are usually simplified and may not represent identity accurately. Use this project as a computer vision learning exercise, not as a decision system for high-stakes or sensitive use cases.

## Project Structure

```text
.
├── gender_detection/
│   ├── data.py          # Dataset loading and image preprocessing
│   └── model.py         # CNN architecture
├── prepare_data.py      # Extract Train.zip, Valid.zip, and Test.zip
├── train.py             # Train, evaluate, save model, save confusion matrix
├── predict.py           # Run inference on one image
├── config.yaml          # Default experiment settings
├── requirements.txt
└── README.md
```

## Dataset Layout

The training code expects this folder structure:

```text
data/gender_data/
├── train/
│   ├── female/
│   └── male/
├── valid/
│   ├── female/
│   └── male/
└── test/
    ├── female/
    └── male/
```

If your data is stored as `Train.zip`, `Valid.zip`, and `Test.zip`, extract it with:

```bash
python prepare_data.py --zip-dir "/path/to/zip/files" --output-dir data/gender_data
```

The extraction script normalizes capitalized split names such as `Train`, `Valid`, and `Test` to the lowercase names expected by the training code.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Train

```bash
python train.py \
  --data-dir data/gender_data \
  --model-path models/gender_cnn_model.keras \
  --epochs 23 \
  --batch-size 32
```

Training saves:

- `models/gender_cnn_model.keras`
- `outputs/confusion_matrix.png`

## Predict

```bash
python predict.py path/to/image.jpg --model-path models/gender_cnn_model.keras
```

Example output:

```text
Prediction: Male
Male probability: 0.9312
```

## Model

The model is intentionally compact:

- three convolution blocks for visual feature extraction
- max pooling for spatial downsampling
- dense layers for binary classification
- sigmoid output trained with binary cross-entropy
- early stopping on validation loss

This keeps the project approachable while still demonstrating a complete machine learning workflow: data preparation, preprocessing, model training, evaluation, saving, and inference.

## GitHub Notes

Large datasets and trained model files are intentionally ignored by Git. Keep source code in the repository and store data/model artifacts separately, or publish them through a release, cloud bucket, or model registry when needed.
