# AI & Machine Learning Internship: Week 1

**Student:** Syeda Sana Shah
**Dataset:** Student Performance Dataset (student-mat.csv, 395 students, 33 original columns)
**Tools:** Python, Pandas, NumPy, Matplotlib, Seaborn, Plotly, SciPy, Scikit-learn

## Completed tasks

- **Task 01: Advanced EDA and data profiling.** Built a data dictionary, checked skewness and kurtosis, compared grades by group, correlation with G3 (Pearson and Spearman), grade progression from G1 to G3, and a speed test of vectorized code.
- **Task 02: Data quality and cleaning.** Wrote an `audit()` function and tested it on a corrupted copy (missing values, duplicates, impossible values). Compared median and KNN imputation with MAE, treated outliers, reviewed students with G3 = 0, and wrote the reusable `clean_data()` function in `cleaning.py`.
- **Task 03: Visualization and hypothesis tests.** Built a dashboard, a lower-triangle heatmap, a pairplot, four statistical tests with effect sizes, an interactive Plotly chart, and five insights.
- **Task 04: Feature engineering and leakage-safe pipeline.** Created six new features, split columns into groups, built Set A (with G1 and G2) and Set B (without them), used a stratified split and cross-validation on training data only, and saved the preprocessor and processed data.

## 5 most important findings

1. **Early grades dominate.** G2 (Pearson 0.90) and G1 (Pearson 0.80) are the strongest links with G3, which is expected because they come from the same course.
2. **Internet access is linked to higher G3.** Mean G3 is 10.62 with internet and 9.41 without (Welch p = 0.0496, Cohen's d = 0.265, a small effect).
3. **Higher education wish is associated with passing.** 68.8% of students who want higher education pass, compared with 35% of those who do not (chi-square p = 0.0039, Cramer's V = 0.145).
4. **Absences are not linearly correlated with G3** (Pearson r = 0.068, p = 0.1772). This does not support Hypothesis 3 from Task 01.
5. **Without G1 and G2, prediction is hard.** Logistic regression reaches accuracy 0.924 with G1 and G2, but only 0.684 without them, close to the dummy baseline of 0.671.

## Difficulties faced

- Setting up Git, GitHub authentication (personal access token) and PowerShell execution policy.
- Running notebooks from VS Code and fixing missing imports and path errors.
- Deciding how to treat ordinal columns that are stored as numbers.
- Speed-up from vectorization was small (1.2x) because the dataset is small.
- Week 1 was due on 19 December 2026, so some tasks were completed after the deadline.

## Files

- `Task01_Advanced_EDA.ipynb`, `Task02_Data_Quality.ipynb`, `Task03_Visualization_Stats.ipynb`, `Task04_Feature_Pipeline.ipynb`
- `cleaning.py`, `data/student_clean.csv`, `cleaning_report.md`
- `data/processed/` (preprocessor and train and test files for Set A and Set B)
- `requirements.txt`, `.gitignore`