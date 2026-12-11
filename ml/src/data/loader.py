"""Load the raw customer churn dataset."""

from pathlib import Path

import pandas as pd

# loader.py -> data -> src -> ml -> project root
PROJECT_ROOT = Path(__file__).resolve().parents[3]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "telco_churn.csv"


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Read a CSV file and return it as a DataFrame."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. "
            "Download it from Kaggle and place it in data/raw/ (see Phase 1)."
        )

    df = pd.read_csv(path)

    if df.empty:
        raise ValueError(f"The file {path} is empty.")

    return df