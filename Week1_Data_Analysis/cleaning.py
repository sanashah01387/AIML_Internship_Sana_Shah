"""Reusable cleaning functions for the student performance dataset."""
import numpy as np
import pandas as pd

VALID_RANGES = {
    "G1": (0, 20), "G2": (0, 20), "G3": (0, 20),
    "Medu": (0, 4), "Fedu": (0, 4), "age": (15, 22),
}
CATEGORICAL_COLS = ["Mjob", "internet"]


def clean_data(df):
    """Return a cleaned copy of df. The input is not changed."""
    out = df.copy()

    # 1. Remove exact duplicate rows
    out = out.drop_duplicates().reset_index(drop=True)

    # 2. Impossible values become NaN, so they are imputed like other gaps
    for col, (low, high) in VALID_RANGES.items():
        if col in out.columns:
            out.loc[(out[col] < low) | (out[col] > high), col] = np.nan

    # 3. Numeric gaps: median of each column
    numeric_cols = out.select_dtypes(include="number").columns
    out[numeric_cols] = out[numeric_cols].fillna(out[numeric_cols].median())

    # 4. Categorical gaps: most frequent value
    for col in CATEGORICAL_COLS:
        if col in out.columns and out[col].isna().any():
            out[col] = out[col].fillna(out[col].mode()[0])

    # 5. Outliers in absences: cap at 1.5 x IQR
    q1, q3 = out["absences"].quantile(0.25), out["absences"].quantile(0.75)
    iqr = q3 - q1
    out["absences"] = out["absences"].clip(lower=q1 - 1.5 * iqr, upper=q3 + 1.5 * iqr)

    # 6. Keep students with G3 = 0, but flag them
    out["g3_zero_flag"] = (out["G3"] == 0).astype(int)

    return out