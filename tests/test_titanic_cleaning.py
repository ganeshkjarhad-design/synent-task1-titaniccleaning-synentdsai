"""Automated tests for Task 1: Titanic Data Cleaning and Preprocessing."""

from pathlib import Path
import sys

import pandas as pd

TASK_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TASK_DIR / "src"))

from data_cleaning import (  # noqa: E402
    clean_titanic_data,
    load_titanic_data,
    run_pipeline,
    validate_cleaned_titanic,
)


def test_raw_dataset_exists_and_loads():
    raw_path = TASK_DIR / "data" / "train.csv"
    assert raw_path.exists(), "Raw Titanic train.csv is missing."
    df = load_titanic_data(raw_path)
    assert df.shape == (891, 12)


def test_cleaning_removes_all_missing_values_and_duplicates():
    raw_df = load_titanic_data(TASK_DIR / "data" / "train.csv")
    # Inject a duplicate row to verify deduplication logic works
    df_with_dup = pd.concat([raw_df, raw_df.iloc[[0]]], ignore_index=True)
    cleaned_df, metrics = clean_titanic_data(df_with_dup)

    assert metrics["duplicates_removed"] == 1
    assert len(cleaned_df) == 891
    assert cleaned_df.isnull().sum().sum() == 0
    assert cleaned_df.duplicated().sum() == 0
    validate_cleaned_titanic(cleaned_df)


def test_missing_value_imputation_details():
    raw_df = load_titanic_data(TASK_DIR / "data" / "train.csv")
    cleaned_df, _ = clean_titanic_data(raw_df)

    # Age should be positive floats without nulls
    assert cleaned_df["age"].isnull().sum() == 0
    assert pd.api.types.is_float_dtype(cleaned_df["age"])
    assert (cleaned_df["age"] > 0).all()

    # Embarked missing rows should be imputed to valid ports
    assert cleaned_df["embarked"].isnull().sum() == 0
    assert set(cleaned_df["embarked"].unique()).issubset({"S", "C", "Q"})

    # Cabin missing rows handled via 'Unknown', deck, and boolean has_cabin
    assert cleaned_df["cabin"].isnull().sum() == 0
    assert "Unknown" in cleaned_df["cabin"].values
    assert pd.api.types.is_bool_dtype(cleaned_df["has_cabin"])
    assert int(cleaned_df["has_cabin"].sum()) == 204


def test_pipeline_creates_and_reloads_outputs():
    run_pipeline(TASK_DIR)
    output_csv = TASK_DIR / "outputs" / "cleaned_titanic.csv"
    report_md = TASK_DIR / "reports" / "titanic_data_quality_report.md"

    assert output_csv.exists(), "Cleaned CSV output was not created."
    assert report_md.exists(), "Data quality report was not created."

    reloaded = pd.read_csv(output_csv)
    assert reloaded.shape == (891, 15)
    assert reloaded.isnull().sum().sum() == 0
    assert "passenger_id" in reloaded.columns
    assert "has_cabin" in reloaded.columns
    assert "family_size" in reloaded.columns
