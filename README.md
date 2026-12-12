# Loan Approval Prediction using Machine Learning
## Project Overview
This project uses applicant profile, financial, and asset-related information to predict whether a loan application will be Approved or Rejected. It covers data exploration, cleaning, visual analysis, model comparison, Random Forest classification, and prediction for a new applicant.
## Objectives
- Explore patterns in loan approvals and rejections.
- Clean the dataset and handle outliers.
- Encode categorical variables for machine learning.
- Compare Logistic Regression, Decision Tree, and Random Forest classifiers.
- Evaluate the selected Random Forest model using accuracy, a confusion matrix, and a classification report.
- Use the trained model to predict loan approval for a new applicant.
## Tools & Libraries
- Python
- Jupyter Notebook
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Joblib
## Dataset
The notebook loads loan_approval_dataset.csv. The original dataset contains 4,269 applicant records and 13 columns. Each row represents one loan applicant.
Feature	Description
loan_id	Applicant/loan record identifier
no_of_dependents	Number of dependents
education	Graduate / Not Graduate
self_employed	Self-employment status
income_annum	Annual income
loan_amount	Requested loan amount
loan_term	Loan term in years
cibil_score	Applicant's CIBIL score
residential_assets_value	Value of residential assets
commercial_assets_value	Value of commercial assets
luxury_assets_value	Value of luxury assets
bank_asset_value	Value of bank assets
loan_status	Target: Approved / Rejected
## Data Cleaning & Preparation
- Removed leading and trailing whitespace from column names and selected categorical values.
- Checked all columns for missing values; the notebook found no missing values.
- Converted loan_id to a string during data preparation and later removed it from the model features.
- Detected and filtered outliers in residential_assets_value and commercial_assets_value using the IQR method. The record count reduced from 4,269 to 4,217 after the residential-asset filter, and to 4,182 after the commercial-asset filter.
- Mapped the target labels: Approved = 1 and Rejected = 0.
- Encoded self_employed using LabelEncoder and education using one-hot encoding.
## Exploratory Data Analysis
The notebook investigates these questions:
1. Does employment type affect loan approval?
2. Do graduates have higher approval rates than non-graduates?
3. Does the number of dependents affect loan approval chances?
4. What is the relationship between applicant income and loan approval?
5. How does loan amount vary between approved and rejected applications?
6. Does CIBIL score influence loan approval?
The analysis also uses an income-versus-loan-amount scatter plot and a correlation heatmap to examine relationships between numerical features.
## Key Findings
- Approval distribution: 62.22% of applications were approved and 37.78% were rejected in the original dataset.
- Employment type: Approval rates were almost identical for self-employed and non-self-employed applicants.
- Education: Graduate and non-graduate applicants had very similar approval rates.
- Dependents: The notebook observes a general decline in approval rate at higher dependent counts, although the rates vary across individual dependent groups.
- Income and loan amount: Average annual income and average requested loan amount were similar between approved and rejected applications in this dataset.
- CIBIL score: Approved applications had a substantially higher average CIBIL score (703.46) than rejected applications (429.47).
- Feature importance: CIBIL score was the leading feature in the fitted Random Forest model (importance approximately 0.83), followed by loan term (0.06) and loan amount (0.03).
## Model Building & Evaluation
The notebook compares three classifiers. In the initial comparison run, the recorded accuracies were:
Model	Accuracy
Logistic Regression	79.93%
Decision Tree	97.97%
Random Forest	97.97%

A separate Random Forest model was then trained using a stratified 80/20 train-test split with n_estimators=200, max_depth=10, and random_state=39.

## Final Random Forest test accuracy: 97.01%

## The final evaluation also reports a confusion matrix of [[300, 16], [9, 512]] and a classification report. These results relate to the notebook's final train-test split; they are distinct from the initial model-comparison run above.

## The trained model is exported using Joblib.
## Conclusion
 The notebook demonstrates a machine learning workflow for loan approval classification, from initial data inspection and preparation through EDA, model comparison, Random Forest evaluation, and applicant prediction. In the fitted Random Forest model, CIBIL score is the most important feature, while the final reported test accuracy is 97.01% on the notebook's stratified test split.

The findings describe the dataset and model evaluation performed in this notebook; they should not be interpreted as a guarantee of outcomes for other applicant populations or future loan applications.

## Author
  Shreeraam Sivaraman
