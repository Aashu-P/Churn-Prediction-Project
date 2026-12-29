import numpy as np
import pandas as pd


NUMERIC_COLUMNS = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]


def prepare_features(rows):
    """Apply the same input cleanup in training and inference."""
    rows = rows.copy()
    for column in NUMERIC_COLUMNS:
        rows[column] = pd.to_numeric(rows[column], errors="coerce").astype(float)

    # In the sample, blank total charges belong to customers with zero tenure.
    no_bills = rows["tenure"].eq(0) & rows["TotalCharges"].isna()
    rows.loc[no_bills, "TotalCharges"] = 0

    categorical_columns = rows.columns.difference(NUMERIC_COLUMNS)
    categorical = rows[categorical_columns].astype(object)
    rows[categorical_columns] = categorical.where(categorical.notna(), np.nan)
    return rows


def score_customers(rows, preprocessor, model):
    features = preprocessor.transform(prepare_features(rows))
    return model.predict_proba(features)[:, 1]
