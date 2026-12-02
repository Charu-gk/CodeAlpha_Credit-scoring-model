Credit Scoring Model

Predicting whether a loan applicant is a good or bad credit risk, using Logistic Regression, Decision Tree and Random Forest on the German Credit dataset.

1. Problem
Given an applicant's financial history and personal details, predict whether they will default (1) or repay (0). In lending, **missing a defaulter costs more than rejecting a good applicant**, so recall on defaulters, ROC-AUC and the cost of errors are used alongside accuracy.

2. Dataset
- Source: German Credit (Statlog), UCI Machine Learning Repository
- Size: 1000 applicants, 20 features, 1 target
- Target: 0 = good credit (700), 1 = bad credit / default (300). The data is imbalanced (70/30).
- Missing values: none
- Amounts are in DM (Deutsche Mark), the original currency.
- Coded values (e.g. `A11`, `A34`) were decoded into readable labels.

Mapping to the task brief: the dataset has no direct "income" column. Financial standing is represented by `checking_status`, `savings_status`, `employment`, and `job`. Debts are represented by `credit_amount`, `installment_commitment`, `existing_credits`, and `other_payment_plans`. Payment history is represented by `credit_history`.

3. Exploratory Findings
- Default rate is highest for applicants with a negative checking balance (about 49%) and lowest for those with no checking account (about 12%).
- Applicants with a "critical account" have the lowest default rate (about 17%). This is counterintuitive and should be treated as an observation about this dataset, not a general rule.
- Defaulters tend to have longer loans (median 24 vs 18 months) and more large loan amounts.

4. Feature Engineering
Four features were created from the financial history, using fixed thresholds so no test information leaks into training:

| Feature | Meaning |
|---|---|
| monthly_payment | credit_amount / duration (repayment burden) |
| amount_per_age | credit_amount / age |
| long_loan | 1 if duration > 24 months |
| age_group | 18-25, 26-35, 36-50, 51+ |

5. Method
1. Stratified 80/20 split (800 train, 200 test), `random_state=42`.
2. A scikit-learn `Pipeline` with a `ColumnTransformer`: standard scaling for numeric columns, one-hot encoding for categorical columns. Preprocessing is learned from training data only.
3. `class_weight="balanced"` to handle the 70/30 imbalance.
4. Three models compared with 5-fold stratified cross-validated ROC-AUC.
5. The decision threshold was chosen on training data only (out-of-fold predictions) by minimizing a cost where a missed defaulter costs 5 times a wrongly rejected good applicant (the cost ratio from the dataset's documentation).

6. Results

Model comparison (default threshold 0.5)

| Model | CV AUC | Accuracy | Precision | Recall | F1 | Test AUC |
|---|---|---|---|---|---|---|
| Random Forest | 0.791 | 0.770 | 0.733 | 0.367 | 0.489 | 0.810 |
| Logistic Regression | 0.767 | 0.730 | 0.533 | 0.800 | 0.640 | 0.800 |
| Decision Tree | 0.702 | 0.615 | 0.407 | 0.617 | 0.490 | 0.665 |

Precision, Recall and F1 are for the default class. Random Forest ranks applicants best but misses most defaulters at the 0.5 cutoff.

After cost-based threshold tuning

| Model | Threshold | Accuracy | Precision | Recall | F1 | Test AUC | Missed | Wrongly rejected | Cost |
|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.26 | 0.580 | 0.408 | 0.883 | 0.558 | 0.80 | 7 | 77 | 112 |
| Random Forest | 0.22 | 0.595 | 0.416 | 0.867 | 0.562 | 0.81 | 8 | 73 | 113 |

Final model: Logistic Regression. Cost is tied with Random Forest, recall is slightly higher, and it is explainable: each feature has a coefficient showing whether it raises or lowers default risk, which matters for credit decisions. Random Forest is a strong alternative (slightly higher AUC).

Confusion matrix (Logistic Regression, threshold 0.26, 200 test applicants)

| | Predicted Good | Predicted Default |
|---|---|---|
| Actual Good | 63 | 77 |
| Actual Default | 7 | 53 |

The model caught 53 of 60 defaulters (recall 0.883) but wrongly flagged 77 of 140 good applicants. Accuracy is low (0.58) by design: the model trades accuracy for catching defaulters.

Key drivers (Logistic Regression coefficients)
- Raise default risk: purpose = education, no property, no credits / all paid, savings below 100 DM, checking balance below 0 DM
- Lower default risk: no checking account, purpose = used car, critical account, savings of 1000+ DM

None of the four engineered features appeared in the top 10, so their added value in this model is limited.

7. Limitations
- The test set has only 200 applicants (60 defaulters), so results can shift noticeably with a different split.
- Logistic Regression at the default 0.5 threshold had a slightly lower cost (102: 12 missed, 42 wrongly rejected) than the tuned versions. The tuned threshold therefore did not give a reliable gain on this small test set.
- The 5:1 cost ratio is an assumption taken from the dataset's documentation, not a real lender's costs.
- The dataset is old (1990s Germany) and has no income column.
- Some patterns (for example the low default rate for critical accounts) are counterintuitive and should not be generalized.
- This is a learning project and must not be used for real lending decisions.

8. Future Work
- Repeated cross-validation for more stable estimates
- Hyperparameter tuning (`RandomizedSearchCV`)
- Testing on a dataset with income and debt ratio, such as "Give Me Some Credit"
- A Streamlit app that returns a probability of default for a new applicant

9. How to Run
pip install pandas numpy scikit-learn matplotlib seaborn

Open the notebook in Google Colab or Jupyter and run all cells from top to bottom (Runtime > Run all).

Tools: Python, pandas, scikit-learn, matplotlib, seaborn
