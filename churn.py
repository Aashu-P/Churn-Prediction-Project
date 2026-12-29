import numpy as np
import pandas as pd
from xgboost import DMatrix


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


def explain_customers(rows, preprocessor, model):
    """Return churn scores, grouped TreeSHAP contributions, and base log-odds."""
    features = preprocessor.transform(prepare_features(rows))
    scores = model.predict_proba(features)[:, 1]

    # Match the early-stopped tree range used by predict_proba.
    shap = model.get_booster().predict(
        DMatrix(features), pred_contribs=True, iteration_range=(0, model.best_iteration + 1)
    )

    columns = {name: names for name, _, names in preprocessor.transformers_}
    encoder = preprocessor.named_transformers_["categorical"].named_steps["encoder"]
    # The encoder emits one column per category, in input column order.
    encoded_sources = np.repeat(columns["categorical"], [len(levels) for levels in encoder.categories_])
    feature_names = [*columns["numeric"], *encoded_sources]
    contributions = pd.DataFrame(shap[:, :-1], columns=feature_names, index=rows.index)
    grouped = contributions.T.groupby(level=0, sort=False).sum().T
    return scores, grouped, shap[:, -1]
