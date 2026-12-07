import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from config import DATA_PATH  # noqa: E402


@pytest.fixture(scope="session")
def raw():
    """The real dataset, as read from disk (before validation)."""
    return pd.read_csv(DATA_PATH, parse_dates=["dteday"])


@pytest.fixture(scope="session")
def data():
    """The real dataset after load_data() (validated, with a `period` column)."""
    from monitor import load_data
    return load_data()
