import argparse
import zipfile
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Extract Train, Valid, and Test ZIP files.")
    parser.add_argument("--zip-dir", required=True, help="Directory containing Train.zip, Valid.zip, Test.zip.")
    parser.add_argument("--output-dir", default="data/gender_data", help="Extraction target directory.")
    return parser.parse_args()


def main():
    args = parse_args()
    zip_dir = Path(args.zip_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for zip_name in ("Train.zip", "Valid.zip", "Test.zip"):
        zip_path = zip_dir / zip_name
        if not zip_path.exists():
            raise FileNotFoundError(f"Missing ZIP file: {zip_path}")

        print(f"Extracting {zip_path} -> {output_dir}")
        with zipfile.ZipFile(zip_path) as archive:
            archive.extractall(output_dir)

    for original, normalized in (("Train", "train"), ("Valid", "valid"), ("Test", "test")):
        original_path = output_dir / original
        normalized_path = output_dir / normalized
        if original_path.exists() and not normalized_path.exists():
            original_path.rename(normalized_path)

    print("Dataset extraction complete.")


if __name__ == "__main__":
    main()
