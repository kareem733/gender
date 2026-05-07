import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from tensorflow.keras.callbacks import EarlyStopping

from gender_detection.data import build_image_datasets
from gender_detection.model import create_cnn_model


def parse_args():
    parser = argparse.ArgumentParser(description="Train a CNN gender classifier.")
    parser.add_argument("--data-dir", default="data/gender_data", help="Dataset root directory.")
    parser.add_argument("--model-path", default="models/gender_cnn_model.keras", help="Saved model path.")
    parser.add_argument("--epochs", type=int, default=23)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, nargs=2, default=(64, 64), metavar=("HEIGHT", "WIDTH"))
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--output-dir", default="outputs", help="Directory for evaluation plots.")
    return parser.parse_args()


def collect_predictions(model, dataset):
    y_true = []
    y_pred = []

    for images, labels in dataset:
        probabilities = model.predict(images, verbose=0).reshape(-1)
        y_pred.extend((probabilities > 0.5).astype(int).tolist())
        y_true.extend(labels.numpy().reshape(-1).astype(int).tolist())

    return y_true, y_pred


def save_confusion_matrix(model, test_dataset, output_dir: Path):
    y_true, y_pred = collect_predictions(model, test_dataset)
    matrix = confusion_matrix(y_true, y_pred)

    display = ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=["Female", "Male"])
    display.plot(cmap="Blues", values_format="d")
    plt.title("Confusion Matrix - Test Set")

    output_dir.mkdir(parents=True, exist_ok=True)
    figure_path = output_dir / "confusion_matrix.png"
    plt.savefig(figure_path, bbox_inches="tight", dpi=160)
    plt.close()
    return figure_path


def main():
    args = parse_args()
    image_size = tuple(args.image_size)

    train_dataset, valid_dataset, test_dataset = build_image_datasets(
        data_dir=args.data_dir,
        image_size=image_size,
        batch_size=args.batch_size,
    )

    model = create_cnn_model(input_shape=(*image_size, 3))
    model.summary()

    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=args.patience,
        restore_best_weights=True,
    )

    model.fit(
        train_dataset,
        epochs=args.epochs,
        validation_data=valid_dataset,
        callbacks=[early_stopping],
    )

    test_loss, test_accuracy = model.evaluate(test_dataset, verbose=1)
    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_accuracy:.4f}")

    output_dir = Path(args.output_dir)
    figure_path = save_confusion_matrix(model, test_dataset, output_dir)

    model_path = Path(args.model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path)

    print(f"Saved model: {model_path}")
    print(f"Saved confusion matrix: {figure_path}")


if __name__ == "__main__":
    main()
