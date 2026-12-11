"""
Task 1: Titanic Data Cleaning and Preprocessing Pipeline.

This module provides beginner-friendly, well-documented functions to load,
inspect, clean, validate, and export the Titanic passenger dataset.
"""

from pathlib import Path
from typing import Any

import pandas as pd


COLUMN_RENAME_MAP = {
    "PassengerId": "passenger_id",
    "Survived": "survived",
    "Pclass": "passenger_class",
    "Name": "full_name",
    "Sex": "sex",
    "Age": "age",
    "SibSp": "siblings_spouses",
    "Parch": "parents_children",
    "Ticket": "ticket_number",
    "Fare": "fare",
    "Cabin": "cabin",
    "Embarked": "embarked",
}

EXPECTED_RAW_COLUMNS = list(COLUMN_RENAME_MAP.keys())


def load_titanic_data(csv_path: Path | str) -> pd.DataFrame:
    """Load the raw Titanic CSV file into a Pandas DataFrame."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at: {path}")

    df = pd.read_csv(path)
    missing_cols = [col for col in EXPECTED_RAW_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing expected columns: {missing_cols}")

    return df


def inspect_titanic_data(df: pd.DataFrame) -> dict[str, Any]:
    """Return a summary dictionary of shape, dtypes, missing values, and duplicates."""
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_values": {col: int(cnt) for col, cnt in df.isnull().sum().items()},
        "duplicate_rows": int(df.duplicated().sum()),
    }


def clean_titanic_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Clean and preprocess the Titanic dataset.

    Steps performed:
    1. Copy the DataFrame to avoid mutating the original raw data.
    2. Record before-cleaning metrics (shape, missing values, duplicates).
    3. Remove duplicate rows if any are present.
    4. Impute missing Age values using group median by (Pclass, Sex),
       with overall median as a safe fallback.
    5. Impute missing Embarked values using the most frequent port (mode).
    6. Handle missing Cabin values by extracting a Deck letter ('Unknown'
       when missing), adding a boolean `has_cabin` indicator, and filling
       missing Cabin strings with 'Unknown'.
    7. Add a helpful `family_size` feature (SibSp + Parch + 1).
    8. Convert columns to appropriate data types and strip whitespace.
    9. Rename raw columns to clean snake_case identifiers.
    10. Record after-cleaning metrics and return (cleaned_df, quality_metrics).
    """
    before_stats = inspect_titanic_data(df)
    cleaned = df.copy()

    # Step 1: Remove exact duplicate rows if any exist
    rows_before_dedup = len(cleaned)
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    duplicates_removed = rows_before_dedup - len(cleaned)

    # Step 2: Impute missing Age using median per (Pclass, Sex) group
    overall_age_median = float(cleaned["Age"].median())
    group_medians = cleaned.groupby(["Pclass", "Sex"])["Age"].transform("median")
    cleaned["Age"] = cleaned["Age"].fillna(group_medians).fillna(overall_age_median)
    cleaned["Age"] = cleaned["Age"].round(1)

    # Step 3: Impute missing Embarked values using the mode
    embarked_mode = str(cleaned["Embarked"].mode()[0])
    cleaned["Embarked"] = cleaned["Embarked"].fillna(embarked_mode).astype(str).str.strip()

    # Step 4: Handle missing Cabin values without dropping 77%+ of rows
    cleaned["has_cabin"] = cleaned["Cabin"].notna()
    cleaned["deck"] = (
        cleaned["Cabin"]
        .fillna("Unknown")
        .astype(str)
        .str.strip()
        .apply(lambda val: "Unknown" if val == "Unknown" else val[0])
    )
    cleaned["Cabin"] = cleaned["Cabin"].fillna("Unknown").astype(str).str.strip()

    # Step 5: Engineer family_size feature and clean text fields
    cleaned["family_size"] = cleaned["SibSp"] + cleaned["Parch"] + 1
    cleaned["Name"] = cleaned["Name"].astype(str).str.strip()
    cleaned["Sex"] = cleaned["Sex"].astype(str).str.strip().str.lower()
    cleaned["Ticket"] = cleaned["Ticket"].astype(str).str.strip()

    # Step 6: Ensure clean numeric data types
    int_cols = ["PassengerId", "Survived", "Pclass", "SibSp", "Parch", "family_size"]
    for col in int_cols:
        cleaned[col] = cleaned[col].astype("int64")
    cleaned["Age"] = cleaned["Age"].astype("float64")
    cleaned["Fare"] = cleaned["Fare"].astype("float64")
    cleaned["has_cabin"] = cleaned["has_cabin"].astype("bool")

    # Step 7: Rename columns to clear, consistent snake_case names
    cleaned = cleaned.rename(columns=COLUMN_RENAME_MAP)

    after_stats = inspect_titanic_data(cleaned)
    quality_metrics = {
        "before": before_stats,
        "after": after_stats,
        "duplicates_removed": int(duplicates_removed),
        "age_overall_median": overall_age_median,
        "embarked_mode": embarked_mode,
        "age_group_medians": {
            f"Pclass={int(pclass)}, Sex={sex}": round(float(val), 2)
            for (pclass, sex), val in df.groupby(["Pclass", "Sex"])["Age"].median().items()
        },
    }
    return cleaned, quality_metrics


def validate_cleaned_titanic(df: pd.DataFrame) -> None:
    """Validate that the cleaned DataFrame satisfies all quality invariants."""
    if df.empty:
        raise ValueError("Cleaned DataFrame is empty.")
    if int(df.isnull().sum().sum()) != 0:
        raise ValueError(f"Cleaned DataFrame still has missing values: {df.isnull().sum().to_dict()}")
    if int(df.duplicated().sum()) != 0:
        raise ValueError("Cleaned DataFrame still contains duplicate rows.")
    if not set(df["survived"].unique()).issubset({0, 1}):
        raise ValueError("Invalid values found in 'survived' column.")
    if not set(df["passenger_class"].unique()).issubset({1, 2, 3}):
        raise ValueError("Invalid values found in 'passenger_class' column.")
    if (df["age"] <= 0).any():
        raise ValueError("Non-positive age values found after cleaning.")
    if (df["fare"] < 0).any():
        raise ValueError("Negative fare values found after cleaning.")


def save_cleaned_titanic(df: pd.DataFrame, output_path: Path | str) -> Path:
    """Save the cleaned DataFrame to CSV."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def generate_data_quality_report(metrics: dict[str, Any], report_path: Path | str) -> Path:
    """Write a markdown data quality report summarizing before/after cleaning metrics."""
    path = Path(report_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    before = metrics["before"]
    after = metrics["after"]

    missing_before_rows = "\n".join(
        f"| `{col}` | {cnt} | {cnt / before['rows'] * 100:.2f}% |"
        for col, cnt in before["missing_values"].items()
    )
    missing_after_rows = "\n".join(
        f"| `{col}` | {cnt} |" for col, cnt in after["missing_values"].items()
    )
    group_median_rows = "\n".join(
        f"- {group}: **{val}** years"
        for group, val in metrics["age_group_medians"].items()
    )

    report_text = f"""# Task 1: Titanic Dataset – Data Quality Report

## 1. Dataset Overview (Before Cleaning)
- **Source File:** `data/train.csv` (Kaggle Titanic Competition)
- **Original Row Count:** {before['rows']}
- **Original Column Count:** {before['columns']}
- **Duplicate Row Count:** {before['duplicate_rows']}

## 2. Missing Values Before Cleaning
| Column | Missing Count | Missing Percentage |
|---|---:|---:|
{missing_before_rows}

## 3. Cleaning Operations Performed
1. **Duplicate Check & Removal:** Verified duplicate records (`{before['duplicate_rows']}` found, `{metrics['duplicates_removed']}` removed).
2. **Missing `Age` Imputation ({before['missing_values']['Age']} missing):** Imputed missing ages using the median age grouped by `Pclass` and `Sex` (preserving age differences across passenger classes and genders):
{group_median_rows}
   - Overall median fallback: **{metrics['age_overall_median']:.1f}** years.
3. **Missing `Embarked` Imputation ({before['missing_values']['Embarked']} missing):** Filled missing embarkation ports with the mode (`'{metrics['embarked_mode']}'` – Southampton).
4. **Missing `Cabin` Handling ({before['missing_values']['Cabin']} missing, {before['missing_values']['Cabin'] / before['rows'] * 100:.2f}%):** Retained all rows instead of dropping them; filled missing values with `'Unknown'`, extracted the cabin deck prefix into `deck`, and created a boolean `has_cabin` indicator column.
5. **Feature Addition & Text Standardization:** Added `family_size` (`SibSp + Parch + 1`) and trimmed whitespace on string fields (`Name`, `Sex`, `Ticket`, `Cabin`, `Embarked`).
6. **Data Type Standardization:** Enforced explicit `int64`, `float64`, `bool`, and clean string types.
7. **Column Renaming:** Standardized all raw columns to descriptive `snake_case` names (`PassengerId` -> `passenger_id`, `Pclass` -> `passenger_class`, `Name` -> `full_name`, `SibSp` -> `siblings_spouses`, `Parch` -> `parents_children`, `Ticket` -> `ticket_number`, etc.).

## 4. Missing Values After Cleaning
| Column | Missing Count |
|---|---:|
{missing_after_rows}

## 5. Final Dataset Summary (After Cleaning)
- **Final Row Count:** {after['rows']}
- **Final Column Count:** {after['columns']}
- **Total Missing Values Remaining:** {sum(after['missing_values'].values())}
- **Duplicate Rows Remaining:** {after['duplicate_rows']}
- **Exported Clean File:** `outputs/cleaned_titanic.csv`
"""
    path.write_text(report_text, encoding="utf-8")
    return path


def run_pipeline(base_dir: Path | str = ".") -> tuple[pd.DataFrame, dict[str, Any]]:
    """Execute the complete Task 1 cleaning pipeline relative to base_dir."""
    root = Path(base_dir)
    raw_df = load_titanic_data(root / "data" / "train.csv")
    cleaned_df, metrics = clean_titanic_data(raw_df)
    validate_cleaned_titanic(cleaned_df)
    save_cleaned_titanic(cleaned_df, root / "outputs" / "cleaned_titanic.csv")
    generate_data_quality_report(metrics, root / "reports" / "titanic_data_quality_report.md")
    return cleaned_df, metrics


if __name__ == "__main__":
    df_clean, report_metrics = run_pipeline(Path(__file__).resolve().parent.parent)
    print(
        f"Cleaning complete! Rows: {report_metrics['after']['rows']}, "
        f"Columns: {report_metrics['after']['columns']}, "
        f"Missing remaining: {sum(report_metrics['after']['missing_values'].values())}"
    )
