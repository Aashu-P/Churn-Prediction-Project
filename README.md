# Telco Customer Churn Prediction

I built a churn scoring workflow to help a telecom retention team decide which customers to review for outreach. On a held-out test set of 1,409 customers, the selected XGBoost model flagged 571 customers and caught **298 of 374 churners (79.7% recall)**. Of the flagged customers, **52.2% churned**.

[Live Streamlit demo](https://telcochurnxgb.streamlit.app/) · [Modeling notebook](notebooks/03_Modeling.ipynb) · [Run locally](#run-locally)

## Data and business goal

The IBM Telco Customer Churn sample has 7,043 customer records, including 1,869 churners (26.5%). The target is whether the customer left within the last month. Predicting that everyone stays would be 73.5% accurate and catch zero churners. I prioritized recall to capture more customers who might be worth contacting and used precision to measure how efficiently the model fills that outreach list. [IBM sample dataset on Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

In the sample, 42.7% of month-to-month customers churned, compared with 11.3% on one-year contracts and 2.8% on two-year contracts. That makes contract type a useful variable to investigate. The comparison alone cannot establish that switching customers to longer contracts would reduce churn.

## Modeling choices

- **Feature preparation.** I dropped the customer ID and kept service, account, billing, and demographic features. All 11 blank total-charge values occurred among zero-tenure customers, so I set those blanks to zero. For other missing values, a fitted pipeline uses numeric medians and the most common categorical values. One-hot encoding handles unordered categories and lets the demo score unseen categories. Scaling gives the regularized logistic baseline comparable numeric feature scales.
- **Model comparison.** Logistic regression was my baseline for a linear decision function. Random forest and XGBoost can capture interactions across features. I weighted churn examples in both tree models and used early stopping for XGBoost to limit extra boosting rounds.
- **Evaluation.** I used a stratified 60/20/20 train, validation, and test split. Preprocessing was fitted inside the cross-validation folds for logistic regression and random forest. XGBoost preprocessing was fitted on the training split, with validation used for early stopping and hyperparameter selection. I selected the cutoff and model on validation before evaluating the fixed decisions on test.
- **Outreach cutoff.** I set an illustrative validation recall target of 80% and picked each model's highest-precision cutoff that met it. XGBoost had the highest validation precision at that coverage (52.1% precision and 80.5% recall at a cutoff of about 0.508). The cutoff controls how many customers get flagged. In practice, I would choose it using outreach capacity, contact cost, and the expected return from an intervention.

## Held-out results

Each model uses its own validation-selected cutoff. Average precision summarizes ranking quality across cutoffs.

| Model | Average precision | Churn recall | Churn precision | Customers flagged |
| --- | ---: | ---: | ---: | ---: |
| **XGBoost** | **0.637** | **79.7%** | **52.2%** | **571** |
| Logistic regression | 0.635 | 80.5% | 50.1% | 601 |
| Random forest | 0.649 | 80.7% | 51.3% | 589 |

Random forest ranked customers slightly better overall on this test set. XGBoost had higher precision at the chosen operating point. Its list contained 273 customers who stayed and missed 76 who churned. This is an estimate of review workload and detection on the sample. Real retention impact would require measuring whether outreach changes customer behavior.

## Explain the model

- **Across customers.** I shuffle one input at a time on the held-out test set and measure how much average precision drops. Contract type and tenure ranked highest, with mean drops of 0.136 and 0.109. Related fields can share predictive information.
- **For one customer.** The demo shows the five largest TreeSHAP contributions alongside the score and outreach flag. I group one-hot columns back into fields like Contract so the chart is easy to read. Positive contributions raise the model score and negative ones lower it. These values explain the prediction in log-odds and use filled-in values for blank fields.

## Run locally

Use Python 3.12. From the repository root:

```bash
python -m venv .venv
```

Activate the environment with `.venv\Scripts\Activate.ps1` on Windows PowerShell or `source .venv/bin/activate` on macOS/Linux. Then run:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Select **Try a sample customer** to fill in a profile and see the churn risk score, retention flag, and factors that moved the score. Edit the form to score a different customer. The fitted model, preprocessor, cutoff, and global importance ranking are bundled in `models/churn_model.pkl`, so the demo runs without retraining.

To reproduce the analysis, install JupyterLab in that environment with `python -m pip install jupyterlab`, launch it with `python -m jupyterlab`, and run the notebooks in order.

| Notebook | What it shows |
| --- | --- |
| [01 · EDA](notebooks/01_eda.ipynb) | Check data quality, class balance, and churn rates by contract |
| [02 · Feature engineering](notebooks/02_Feature_Eng.ipynb) | Explore manual encodings before building the fitted pipeline |
| [03 · Modeling](notebooks/03_Modeling.ipynb) | Compare models, evaluate on test, explain predictions, and export the bundle |
| [04 · Inference demo](notebooks/04_Demo.ipynb) | Score example customers and check missing and unseen inputs |

## What I would validate before rollout

I would test on a later customer cohort with inputs captured before the outcome window, audit score and error rates across groups including age and gender, and check score calibration before using the values as probabilities. I would then run a controlled outreach pilot to measure incremental retention and cost per saved customer.

Built by **Aashu P**.
