from pathlib import Path

import pandas as pd
from omegaconf import OmegaConf

from src.basic_cleaning.run import clean_price_and_dates
from src.data_check import test_data as checks


ROOT = Path(__file__).resolve().parents[1]


def load_cleaned_sample(name):
    config = OmegaConf.load(ROOT / "config.yaml")
    raw = pd.read_csv(ROOT / "components" / "get_data" / "data" / name)
    return clean_price_and_dates(raw, config.etl.min_price, config.etl.max_price)


def test_official_sample1_passes_initial_validation():
    data = load_cleaned_sample("sample1.csv")
    checks.test_column_names(data)
    checks.test_neighborhood_names(data)
    checks.test_row_count(data)
    checks.test_price_range(data, 10, 350)
    checks.test_proper_boundaries(data)


def test_official_sample2_passes_after_geographic_filter():
    data = load_cleaned_sample("sample2.csv")
    checks.test_column_names(data)
    checks.test_neighborhood_names(data)
    checks.test_row_count(data)
    checks.test_price_range(data, 10, 350)
    checks.test_proper_boundaries(data)


def test_cleaning_drops_rows_outside_nyc_boundaries():
    raw = pd.DataFrame({
        "price": [100, 100],
        "last_review": ["2019-01-01", "2019-01-01"],
        "longitude": [-73.95, -74.50],
        "latitude": [40.70, 40.70],
    })
    cleaned = clean_price_and_dates(raw, 10, 350)
    assert cleaned["longitude"].tolist() == [-73.95]
