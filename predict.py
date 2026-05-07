import argparse
from pathlib import Path

from tensorflow.keras.models import load_model

from gender_detection.data import preprocess_image


def parse_args():
    parser = argparse.ArgumentParser(description="Predict gender for a single image.")
    parser.add_argument("image", help="Path to an input image.")
    parser.add_argument("--model-path", default="models/gender_cnn_model.keras")
    parser.add_argument("--image-size", type=int, nargs=2, default=(64, 64), metavar=("HEIGHT", "WIDTH"))
    parser.add_argument("--threshold", type=float, default=0.5)
    return parser.parse_args()


def main():
    args = parse_args()
    model_path = Path(args.model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    model = load_model(model_path)
    _, image_array = preprocess_image(args.image, tuple(args.image_size))
    probability = float(model.predict(image_array, verbose=0)[0][0])
    label = "Male" if probability > args.threshold else "Female"

    print(f"Prediction: {label}")
    print(f"Male probability: {probability:.4f}")


if __name__ == "__main__":
    main()
