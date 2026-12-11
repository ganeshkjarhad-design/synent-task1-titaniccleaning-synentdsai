# Task 1: Titanic Dataset – Data Quality Report

## 1. Dataset Overview (Before Cleaning)
- **Source File:** `data/train.csv` (Kaggle Titanic Competition)
- **Original Row Count:** 891
- **Original Column Count:** 12
- **Duplicate Row Count:** 0

## 2. Missing Values Before Cleaning
| Column | Missing Count | Missing Percentage |
|---|---:|---:|
| `PassengerId` | 0 | 0.00% |
| `Survived` | 0 | 0.00% |
| `Pclass` | 0 | 0.00% |
| `Name` | 0 | 0.00% |
| `Sex` | 0 | 0.00% |
| `Age` | 177 | 19.87% |
| `SibSp` | 0 | 0.00% |
| `Parch` | 0 | 0.00% |
| `Ticket` | 0 | 0.00% |
| `Fare` | 0 | 0.00% |
| `Cabin` | 687 | 77.10% |
| `Embarked` | 2 | 0.22% |

## 3. Cleaning Operations Performed
1. **Duplicate Check & Removal:** Verified duplicate records (`0` found, `0` removed).
2. **Missing `Age` Imputation (177 missing):** Imputed missing ages using the median age grouped by `Pclass` and `Sex` (preserving age differences across passenger classes and genders):
- Pclass=1, Sex=female: **35.0** years
- Pclass=1, Sex=male: **40.0** years
- Pclass=2, Sex=female: **28.0** years
- Pclass=2, Sex=male: **30.0** years
- Pclass=3, Sex=female: **21.5** years
- Pclass=3, Sex=male: **25.0** years
   - Overall median fallback: **28.0** years.
3. **Missing `Embarked` Imputation (2 missing):** Filled missing embarkation ports with the mode (`'S'` – Southampton).
4. **Missing `Cabin` Handling (687 missing, 77.10%):** Retained all rows instead of dropping them; filled missing values with `'Unknown'`, extracted the cabin deck prefix into `deck`, and created a boolean `has_cabin` indicator column.
5. **Feature Addition & Text Standardization:** Added `family_size` (`SibSp + Parch + 1`) and trimmed whitespace on string fields (`Name`, `Sex`, `Ticket`, `Cabin`, `Embarked`).
6. **Data Type Standardization:** Enforced explicit `int64`, `float64`, `bool`, and clean string types.
7. **Column Renaming:** Standardized all raw columns to descriptive `snake_case` names (`PassengerId` -> `passenger_id`, `Pclass` -> `passenger_class`, `Name` -> `full_name`, `SibSp` -> `siblings_spouses`, `Parch` -> `parents_children`, `Ticket` -> `ticket_number`, etc.).

## 4. Missing Values After Cleaning
| Column | Missing Count |
|---|---:|
| `passenger_id` | 0 |
| `survived` | 0 |
| `passenger_class` | 0 |
| `full_name` | 0 |
| `sex` | 0 |
| `age` | 0 |
| `siblings_spouses` | 0 |
| `parents_children` | 0 |
| `ticket_number` | 0 |
| `fare` | 0 |
| `cabin` | 0 |
| `embarked` | 0 |
| `has_cabin` | 0 |
| `deck` | 0 |
| `family_size` | 0 |

## 5. Final Dataset Summary (After Cleaning)
- **Final Row Count:** 891
- **Final Column Count:** 15
- **Total Missing Values Remaining:** 0
- **Duplicate Rows Remaining:** 0
- **Exported Clean File:** `outputs/cleaned_titanic.csv`
