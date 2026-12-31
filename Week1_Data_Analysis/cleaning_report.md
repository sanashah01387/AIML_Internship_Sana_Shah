# Cleaning Report

Rows before cleaning: 395
Rows after cleaning: 395

## Decisions
- Duplicate rows: removed exact duplicates (none found in the original data).
- Impossible values (outside the valid ranges): set to NaN, then imputed.
- Numeric gaps: filled with the median of each column.
- Categorical gaps (Mjob, internet): filled with the most frequent value.
- Outliers in absences: capped at 1.5 x IQR. Values are kept, not removed.
- Students with G3 = 0: kept and flagged in the column g3_zero_flag.
- Output file: data/student_clean.csv (separator is semicolon).
