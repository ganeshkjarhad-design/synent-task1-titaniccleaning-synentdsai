# Titanic Data Cleaning & Preprocessing

**Synent Technologies – Data Science Internship | Task 1**

---

## 1. Project Title
**Titanic Passenger Dataset – Data Cleaning & Preprocessing Pipeline**

## 2. Internship Task Number
**Task 1:** Data Cleaning & Preprocessing (`synent-task1-titaniccleaning-synentdsai`)

## 3. Problem Statement
Raw real-world datasets frequently contain missing values, inconsistent text formatting, unclear column names, and mixed data types. In the Titanic dataset (`train.csv`), `Age` (19.87%), `Cabin` (77.10%), and `Embarked` (0.22%) contain missing values. Passing uncleaned records directly into analysis or machine learning models risks dropping valuable data or producing skewed results.

## 4. Objective
- Inspect dataset dimensions, column names, data types, missing values, and duplicate rows.
- Apply thoughtful, domain-appropriate imputation for `Age` and `Embarked`.
- Handle `Cabin` missingness cleanly without discarding 77% of the dataset.
- Standardize data types, engineer `family_size` and `deck`, rename columns to consistent `snake_case`, validate invariants, and export `outputs/cleaned_titanic.csv`.
- Generate a complete Data Quality Report (`reports/titanic_data_quality_report.md`) and verify everything with `pytest`.

## 5. Dataset Source
- **Official Source:** [Kaggle – Titanic: Machine Learning from Disaster](https://www.kaggle.com/c/titanic/data) (`train.csv`)
- **Attribution / Mirror Used:** Public Titanic training CSV (`891` rows × `12` columns, matching Kaggle's `train.csv` schema).

## 6. Dataset Description
| Column | Description |
|---|---|
| `PassengerId` | Unique passenger identifier |
| `Survived` | Survival indicator (`0` = No, `1` = Yes) |
| `Pclass` | Ticket class (`1` = 1st, `2` = 2nd, `3` = 3rd) |
| `Name` | Passenger full name |
| `Sex` | Gender (`male` / `female`) |
| `Age` | Age in years |
| `SibSp` | Number of siblings/spouses aboard |
| `Parch` | Number of parents/children aboard |
| `Ticket` | Ticket number |
| `Fare` | Passenger fare |
| `Cabin` | Cabin identifier |
| `Embarked` | Port of embarkation (`C` = Cherbourg, `Q` = Queenstown, `S` = Southampton) |

## 7. Tools and Technologies
- Python 3.11.9
- Pandas 2.2.3 & NumPy 2.4.6
- Matplotlib 3.11.2 & Seaborn 0.13.2
- Jupyter Notebook (`nbformat` / `nbclient`)
- Pytest 9.2.0

## 8. Folder Structure
```text
Task1_Titanic_Data_Cleaning/
├── data/
│   └── train.csv
├── notebooks/
│   └── Titanic_Data_Cleaning.ipynb
├── outputs/
│   └── cleaned_titanic.csv
├── reports/
│   ├── titanic_data_quality_report.md
│   └── testing_report.md
├── src/
│   └── data_cleaning.py
├── tests/
│   └── test_titanic_cleaning.py
├── .gitignore
├── README.md
└── requirements.txt
```

## 9. Implementation Steps
1. **Load & Audit:** Loaded `data/train.csv` (`891` rows, `12` columns) and recorded baseline missingness and duplicates.
2. **Duplicate Removal:** Checked for exact duplicate rows (`0` found, `0` removed; deduplication verified via unit tests).
3. **Group-Based Age Imputation:** Imputed the `177` missing `Age` values using the median age grouped by `Pclass` and `Sex` (with overall median `28.0` as fallback).
4. **Mode Embarked Imputation:** Filled the `2` missing `Embarked` records with the mode (`'S'`, Southampton).
5. **Cabin Preservation:** Filled the `687` missing `Cabin` values with `'Unknown'`, extracted the cabin `deck` letter, and created a boolean `has_cabin` column (`204` `True`, `687` `False`).
6. **Feature & Type Standardization:** Added `family_size` (`SibSp + Parch + 1`), stripped whitespace, standardized lowercase `sex`, enforced `int64`/`float64`/`bool` types, and renamed columns to `snake_case`.
7. **Validation & Export:** Asserted 0 missing values, 0 duplicates, and valid numeric ranges before exporting `outputs/cleaned_titanic.csv` and `reports/titanic_data_quality_report.md`.

## 10. Data Analysis & Quality Verification
The notebook [Titanic_Data_Cleaning.ipynb](notebooks/Titanic_Data_Cleaning.ipynb) compares missing values before cleaning and visualizes survival rates across `passenger_class` and `has_cabin`.

## 11. Actual Results
- **Original Shape:** `891` rows × `12` columns (`866` total missing values across `Age`, `Cabin`, `Embarked`)
- **Final Shape:** `891` rows × `15` columns (`0` missing values, `0` duplicates)
- **Age Group Medians Applied:**
  - `Pclass=1, Sex=female`: **35.0** yrs | `Pclass=1, Sex=male`: **40.0** yrs
  - `Pclass=2, Sex=female`: **28.0** yrs | `Pclass=2, Sex=male`: **30.0** yrs
  - `Pclass=3, Sex=female`: **21.5** yrs | `Pclass=3, Sex=male`: **25.0** yrs
- **Saved Output:** `outputs/cleaned_titanic.csv` (verified reloadable with Pandas)

## 12. Key Findings
- Over three-quarters (`77.10%`) of `Cabin` records are missing; dropping those rows would throw away most of the dataset, whereas adding `has_cabin` and `deck` preserves all 891 passengers while retaining cabin signal.
- Median passenger age differs significantly by ticket class (`35–40` in 1st class vs. `21.5–25` in 3rd class), making grouped median imputation far more accurate than a single global median.

## 13. Conclusion
The Titanic cleaning pipeline transforms raw passenger records into a fully validated, zero-missing-value dataset (`891` × `15`) ready for exploratory analysis and predictive modeling.

## 14. Installation Instructions
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 15. How to Run the Notebook & Pipeline
Run the cleaning script directly:
```bash
python src/data_cleaning.py
```
Or launch Jupyter and open `notebooks/Titanic_Data_Cleaning.ipynb`:
```bash
jupyter notebook notebooks/Titanic_Data_Cleaning.ipynb
```

## 16. Testing Instructions
Run the automated Pytest suite from inside `Task1_Titanic_Data_Cleaning/`:
```bash
python -m pytest tests -v
```
See `reports/testing_report.md` for full test results.

## 17. References
- Kaggle Titanic Dataset: https://www.kaggle.com/c/titanic/data
- Pandas Documentation: https://pandas.pydata.org/docs/
- Seaborn Documentation: https://seaborn.pydata.org/
