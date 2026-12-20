
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile
import shutil
import io


# Project directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Dataset storage location
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

# UCI dataset download URL
DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/222/"
    "bank+marketing.zip"
)

ZIP_PATH = RAW_DATA_DIR / "bank_marketing.zip"
CSV_PATH = RAW_DATA_DIR / "bank-full.csv"


def download_dataset():
    """Download and extract the UCI Bank Marketing dataset."""

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    if CSV_PATH.exists():
        print("Dataset already exists.")
        print(f"Location: {CSV_PATH}")
        return

    print("Downloading Bank Marketing dataset...")

    urlretrieve(DATASET_URL, ZIP_PATH)

    print("Download completed.")
    print("Extracting dataset...")

    found = False

    with ZipFile(ZIP_PATH, "r") as zip_file:

        for name in zip_file.namelist():

            # Check directly for CSV
            if Path(name).name.lower() == "bank-full.csv":

                with zip_file.open(name) as source:
                    with open(CSV_PATH, "wb") as destination:
                        shutil.copyfileobj(source, destination)

                found = True
                break

            # Check inside nested ZIP files
            if name.lower().endswith(".zip"):

                with zip_file.open(name) as nested_file:

                    nested_data = io.BytesIO(nested_file.read())

                    with ZipFile(nested_data, "r") as nested_zip:

                        for nested_name in nested_zip.namelist():

                            if Path(nested_name).name.lower() == "bank-full.csv":

                                with nested_zip.open(nested_name) as source:
                                    with open(CSV_PATH, "wb") as destination:
                                        shutil.copyfileobj(
                                            source, destination
                                        )

                                found = True
                                break

                if found:
                    break

    if not found:
        raise FileNotFoundError(
            "bank-full.csv was not found in the downloaded ZIP files."
        )

    print("Dataset extracted successfully.")
    print(f"Saved at: {CSV_PATH}")

    # Remove downloaded archive
    ZIP_PATH.unlink(missing_ok=True)


if __name__ == "__main__":
    download_dataset()
