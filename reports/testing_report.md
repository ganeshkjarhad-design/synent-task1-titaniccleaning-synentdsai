# Testing Report – Task 1: Titanic Data Cleaning & Preprocessing

- **Test Runner:** `pytest 9.2.0` (`Python 3.11.9`)
- **Command Run:** `python -m pytest Task1_Titanic_Data_Cleaning/tests -v` (also verified in full workspace run: `10 passed in 4.93s`)
- **Notebook Verification:** `Titanic_Data_Cleaning.ipynb` executed end-to-end (`17` cells, 0 errors)

## Test Cases Executed
| Test Case | Purpose | Result |
|---|---|---|
| `test_raw_dataset_exists_and_loads` | Verifies `data/train.csv` exists and loads `(891, 12)` | PASSED |
| `test_cleaning_removes_all_missing_values_and_duplicates` | Verifies deduplication (`1` injected duplicate removed), 0 nulls, 0 duplicates, and validation invariants | PASSED |
| `test_missing_value_imputation_details` | Verifies `age` floats > 0, `embarked` in `{S, C, Q}`, `'Unknown'` cabin handling, and `has_cabin` count (`204`) | PASSED |
| `test_pipeline_creates_and_reloads_outputs` | Verifies `outputs/cleaned_titanic.csv` (`891` × `15`, reloadable) and `reports/titanic_data_quality_report.md` exist | PASSED |

**Status:** ALL 4 TESTS PASSED
