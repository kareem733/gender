from pathlib import Path

import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.utils import image_dataset_from_directory

CLASS_NAMES = ("female", "male")


def build_image_datasets(
    data_dir: str | Path,
    image_size: tuple[int, int] = (64, 64),
    batch_size: int = 32,
):
    """Create TensorFlow datasets from train, valid, and test folders."""
    data_path = Path(data_dir)
    datasets = {}

    for split in ("train", "valid", "test"):
        split_path = data_path / split
        if not split_path.exists():
            raise FileNotFoundError(f"Missing split directory: {split_path}")

        dataset = image_dataset_from_directory(
            split_path,
            labels="inferred",
            label_mode="binary",
            class_names=list(CLASS_NAMES),
            image_size=image_size,
            batch_size=batch_size,
            shuffle=split == "train",
        )
        datasets[split] = dataset.map(
            lambda images, labels: (images / 255.0, labels),
            num_parallel_calls=tf.data.AUTOTUNE,
        ).prefetch(tf.data.AUTOTUNE)

    return datasets["train"], datasets["valid"], datasets["test"]


def preprocess_image(image_path: str | Path, image_size: tuple[int, int] = (64, 64)):
    """Load one image and return the display image plus a model-ready tensor."""
    image = Image.open(image_path).convert("RGB")
    height, width = image_size
    resized = image.resize((width, height))
    array = np.asarray(resized, dtype=np.float32) / 255.0
    return image, np.expand_dims(array, axis=0)
