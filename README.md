# Telco Customer Churn Prediction

## Project Overview

Customer churn is a major challenge for telecommunications companies. Losing customers directly affects revenue, making it important to identify customers who are likely to leave and understand the factors associated with their decisions.

This project develops a Machine Learning classification solution to predict customer churn using the IBM Telco Customer Churn dataset. Beyond building a predictive model, the project explores customer behavior, evaluates multiple classification algorithms, addresses class imbalance, and translates analytical findings into actionable business recommendations.

## Business Objectives

- Predict whether a customer is likely to leave the company.
- Identify the customer characteristics most associated with churn.
- Analyze churn patterns across different customer segments.
- Evaluate different Machine Learning models and classification thresholds.
- Provide data-driven recommendations to support customer retention strategies.

## Dataset

The project uses the **IBM Telco Customer Churn dataset**.

- 7,043 customer records.
- 21 original columns.
- Customer demographics, subscribed services, contract details, payment methods, and billing information.
- Target variable: `Churn` (Yes/No).

The target variable was encoded as:
- `0`: No Churn
- `1`: Churn

The `customerID` column was excluded from model training because it is an identifier rather than a meaningful predictive feature.

## Project Workflow

### 1. Data Understanding & Exploratory Data Analysis (EDA)

- Explored dataset dimensions, data types, and descriptive statistics.
- Investigated missing values and data quality issues.
- Analyzed the distribution of the target variable.
- Examined relationships between customer characteristics and churn.
- Explored churn patterns across contract types, tenure, and subscribed services.

### 2. Data Preprocessing

Prepared the data for Machine Learning through:

- Converted `TotalCharges` to a numeric data type.
- Handled 11 missing values in `TotalCharges` using median imputation.
- Separated numerical and categorical features.
- Applied `StandardScaler` to numerical features.
- Applied `OneHotEncoder` to categorical features.
- Used `ColumnTransformer` and Scikit-learn Pipelines to organize preprocessing and model training.
- Split the data into training and testing sets using an 80/20 stratified split.

### 3. Machine Learning Modeling

Trained and compared multiple classification algorithms:

- Logistic Regression
- Class-Weighted Logistic Regression
- Decision Tree
- Random Forest

Since the dataset contains fewer churned customers than non-churned customers, class weighting was applied to help the models pay more attention to the minority class.

**Class imbalance was handled using `class_weight='balanced'`, not over-sampling or under-sampling.**

### 4. Model Evaluation

Evaluated model performance using multiple metrics rather than relying on accuracy alone:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Average Precision
- Confusion Matrix
- Stratified Cross-Validation

This was particularly important because missing a customer who is likely to churn can be costly for a business.

### 5. Hyperparameter Tuning

Applied `RandomizedSearchCV` with 5-fold cross-validation to optimize the Random Forest model.

The search explored different combinations of:

- Number of estimators
- Maximum tree depth
- Minimum samples per split
- Minimum samples per leaf
- Maximum features
- Class weighting

The tuning process was evaluated using F1-score. The tuned model was compared with the original Random Forest to assess whether optimization provided a meaningful improvement.

### 6. Classification Threshold Analysis

Instead of relying only on the default classification threshold, different thresholds were evaluated:

`0.3`, `0.4`, `0.5`, `0.6`, and `0.7`.

This analysis demonstrated the trade-off between Precision and Recall and helped select a threshold of `0.5` based on the highest F1-score among the tested thresholds.

## Final Model Performance

**Selected Model: Tuned Random Forest**

<|-- metrics --|>

| Metric | Result |
|---|---:|
| Accuracy | 75.59% |
| Precision (Churn) | 52.68% |
| Recall (Churn) | 78.88% |
| F1-score (Churn) | 63.17% |
| ROC-AUC | 84.32% |
| Average Precision | 65.30% |

The model achieved a churn recall of approximately 78.88%, identifying a substantial proportion of customers who actually churned.

The results also highlight the trade-off between identifying more potential churners and reducing false positive predictions.

## Key Findings & Customer Insights

The analysis revealed several important churn patterns:

- **Contract Type:** Month-to-month customers showed considerably higher churn rates than customers with one-year or two-year contracts.
- **Customer Tenure:** Customers within their first 12 months showed particularly high churn rates.
- **Online Security:** Customers without Online Security services had higher observed churn rates.
- **Technical Support:** Customers without Tech Support also showed higher observed churn rates.

### High-Risk Customer Segment

The analysis identified month-to-month customers with 0–12 months of tenure as a particularly important segment:

- Total customers: 1,994
- Churned customers: 1,024
- Churn rate: 51.35%

These findings represent associations in the dataset and do not establish that any individual service or contract type directly causes churn.

## Business Recommendations

Based on the analysis, the following retention strategies are recommended:

1. **Early Retention Programs:** Prioritize customer engagement during the first 12 months.
2. **Contract Incentives:** Encourage month-to-month customers to consider longer-term contracts.
3. **Service Bundling:** Promote Online Security and Technical Support services.
4. **Targeted Retention Campaigns:** Use churn predictions to prioritize customers with higher estimated churn risk.
5. **Performance Monitoring:** Track retention campaign outcomes and continuously monitor model performance.

## Technologies & Tools

- Python
- Pandas & NumPy
- Matplotlib & Seaborn
- Scikit-learn
- Random Forest & Logistic Regression
- Joblib
- Google Colab
- Git & GitHub

## Repository Structure

```text
telco-customer-churn-prediction/
│
├── Telco_Customer_Churn.ipynb
├── telco_churn_model.pkl
├── churn_threshold.pkl
├── requirements.txt
└── README.md
```

## Model Artifacts

The trained model and selected classification threshold were saved using Joblib:

- `telco_churn_model.pkl`
- `churn_threshold.pkl`

These files preserve the trained model and the selected decision threshold for future use.

## Conclusion

This project demonstrates an end-to-end Machine Learning workflow, starting from data exploration and preprocessing through model development, evaluation, hyperparameter tuning, and business interpretation.

The main objective was not simply to maximize accuracy, but to build a model that can help identify customers at risk of churn and turn analytical findings into practical customer retention strategies.
