
# Project Verification Log

## 13 December 2026 - Part A

### Environment and Repository Verification

| Check | Result | Status |
|---|---|---|
| Virtual environment | Activated successfully | PASS |
| Required libraries | NumPy, Pandas, SciPy and scikit-learn imported | PASS |
| GitHub repository | Public repository created | PASS |
| Git push | Main branch pushed successfully | PASS |

### Data Generation and Cleaning

| Check | Result | Status |
|---|---|---|
| Raw order count | 12,400 | PASS |
| Duplicate records | 400 removed | PASS |
| Invalid records | 40 removed | PASS |
| Cleaned order count | 11,960 | PASS |
| Training dataset | 9,568 rows | PASS |
| Testing dataset | 2,392 rows | PASS |
| Training outliers | 124 flagged and retained | PASS |
| Testing outliers | 30 flagged and retained | PASS |
| Missing cells in tracked training columns | 0 after imputation | PASS |
| Missing cells in tracked testing columns | 0 after imputation | PASS |
| Cleaning assertions | All executed successfully | PASS |

### Statistical Analysis Verification

| Check | Result | Status |
|---|---|---|
| Dataset merging | 9,568 training rows retained | PASS |
| Pandas and NumPy late delivery difference | 0.0 | PASS |
| Pandas and NumPy mean delivery difference | 1.0658141036401503e-13 | PASS |
| Exploratory data analysis | Completed successfully | PASS |
| Data quality assessment | Completed successfully | PASS |
| Weather hypothesis test | Mann-Whitney U executed | PASS |
| City hypothesis test | Kruskal-Wallis executed | PASS |
| Payment and cancellation test | Chi-square executed | PASS |
| Confidence interval | 53.6249 to 54.2083 minutes | PASS |
| City normality verification | Completed successfully | PASS |

### Issues Encountered and Resolved

- Missing Python libraries: installed required dependencies.
- String dtype compatibility: updated string column selection.
- Incorrect Pandas DataFrame spelling: corrected the method name.
- Incorrect delivery time column name: corrected the column reference.
- Incorrect random_stats argument: replaced with random_state.
- GitHub authentication issue: resolved using device authentication.

### Final Data Validation

| Check | Result | Status |
|---|---|---|
| Missing values across all imputed training columns | 0 | PASS |
| Missing values across all imputed testing columns | 0 | PASS |
| Overlapping train-test order IDs | 0 | PASS |

Both imputed datasets contain no missing values.
Training and testing datasets have no overlapping order IDs.

### Additional Verification Completed

- Training dataset missing values: 0.
- Testing dataset missing values: 0.
- Overlapping train-test order IDs: 0.
- Automated Part A report generation passed.
- Cleaning and statistical analysis scripts executed successfully.

### Final Verification

- README data dictionary reviewed.
- Raw dataset row count verified: 12,400.
- Raw missing cell count verified: 1,245.
- Cleaning audit table includes raw dataset statistics.
- Missing values across all imputed columns: 0.
- Overlapping train and test order IDs: 0.
- Pandas and NumPy verification passed.
- Statistical hypothesis testing completed.
- City normality verification completed.
- Automatic generation of the complete Part A report
  tested successfully using partA_run_all.py.
- Final report reviewed for completeness.