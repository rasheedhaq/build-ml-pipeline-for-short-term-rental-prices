#!/usr/bin/env python
"""Download a W&B artifact, perform basic cleaning, and log the result."""

import argparse
import logging
import tempfile
from pathlib import Path

import pandas as pd
import wandb


logging.basicConfig(level=logging.INFO, format="%(asctime)-15s %(message)s")
logger = logging.getLogger()


def clean_price_and_dates(data, min_price, max_price):
    """Retain accepted prices and parse dates without imputing missing values."""
    if min_price >= max_price:
        raise ValueError("min_price must be lower than max_price")
    missing = {"price", "last_review"}.difference(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    cleaned = data.copy()
    cleaned["price"] = pd.to_numeric(cleaned["price"], errors="coerce")
    cleaned = cleaned.loc[cleaned["price"].between(min_price, max_price)].copy()
    cleaned["last_review"] = pd.to_datetime(cleaned["last_review"], errors="coerce")
    if {"longitude", "latitude"}.issubset(cleaned.columns):
        idx = cleaned["longitude"].between(-74.25, -73.50) & cleaned["latitude"].between(40.5, 41.2)
        cleaned = cleaned.loc[idx].copy()
    return cleaned


def go(args):
    with wandb.init(job_type="basic_cleaning") as run:
        run.config.update(vars(args))
        logger.info("Downloading input artifact %s", args.input_artifact)
        source = run.use_artifact(args.input_artifact).file()
        data = pd.read_csv(source)
        logger.info("Filtering prices to [%s, %s] and converting last_review",
                    args.min_price, args.max_price)
        cleaned = clean_price_and_dates(data, args.min_price, args.max_price)
        logger.info("Retained %s of %s rows; missing values are not imputed",
                    len(cleaned), len(data))
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "clean_sample.csv"
            logger.info("Saving cleaned CSV without an index")
            cleaned.to_csv(output, index=False)
            artifact = wandb.Artifact(
                args.output_artifact,
                type=args.output_type,
                description=args.output_description,
            )
            artifact.add_file(str(output))
            logger.info("Uploading cleaned artifact %s", args.output_artifact)
            run.log_artifact(artifact).wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Perform basic data cleaning")

    parser.add_argument(
        "--input_artifact",
        type=str,
        help="Input W&B artifact including a version or alias",
        required=True,
    )
    parser.add_argument(
        "--output_artifact",
        type=str,
        help="Name of the cleaned W&B artifact",
        required=True,
    )
    parser.add_argument(
        "--output_type",
        type=str,
        help="W&B type of the cleaned artifact",
        required=True,
    )
    parser.add_argument(
        "--output_description",
        type=str,
        help="Description of the cleaned artifact",
        required=True,
    )
    parser.add_argument(
        "--min_price",
        type=float,
        help="Minimum accepted nightly price, inclusive",
        required=True,
    )
    parser.add_argument(
        "--max_price",
        type=float,
        help="Maximum accepted nightly price, inclusive",
        required=True,
    )

    args = parser.parse_args()
    go(args)
