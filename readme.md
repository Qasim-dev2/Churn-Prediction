# Customer Behavior Analytics & Churn Prediction Dashboard

A professional Streamlit dashboard for analyzing customer behavior and predicting churn risk using the IBM Telco Customer Churn dataset.

## Project Overview

This project was built for a Machine Learning internship task. It combines exploratory data analysis, customer segmentation, model performance reporting, and an interactive churn prediction form.

The dashboard uses a saved Logistic Regression model and scaler to estimate churn probability for an individual customer profile.

## Project Folder

Main folder:

```text
CODE BASE TASK 1 VS
```

This is the complete Task 1 project folder. It includes the dashboard code, Task 1 notebook, dataset file, saved model, saved scaler, requirement file, and documentation.

For a detailed explanation of every file in this folder, read:

```text
FOLDER_DETAILS.md
```

## Tech Stack

- Frontend: Streamlit
- Backend: Python
- Data Analysis: Pandas, NumPy
- Visualization: Plotly
- Machine Learning: Scikit-Learn
- Dataset: IBM Telco Customer Churn Dataset
- Final Model: Logistic Regression

## Required Project Files

Keep these files in the same folder:

```text
app.py
Task1.ipynb
WA_Fn-UseC_-Telco-Customer-Churn.csv
churn_model.pkl
scaler.pkl
requirments.txt
readme.md
FOLDER_DETAILS.md
```

Important Task 1 files:

- Task 1 notebook file: `Task1.ipynb`
- Task 1 requirement file: `requirments.txt`
- Dataset file: `WA_Fn-UseC_-Telco-Customer-Churn.csv`
- Streamlit dashboard file: `app.py`
- Saved model file: `churn_model.pkl`
- Saved scaler file: `scaler.pkl`

## Dashboard Pages

1. Dashboard Overview
   - Total customers
   - Churned customers
   - Retained customers
   - Churn rate
   - Churn distribution
   - Contract distribution
   - Churn rate by contract and tenure group

2. Data Analysis
   - Dataset preview
   - Dataset shape
   - Missing value summary
   - Summary statistics
   - Contract, service, payment, billing, tenure, and charge visualizations
   - Correlation heatmap

3. Customer Segmentation
   - Low Value, Medium Value, and High Value customer groups
   - Segment counts
   - Segment pie chart
   - Segment bar chart
   - Segment churn-rate chart
   - Segment observations

4. Model Performance
   - Logistic Regression and Random Forest comparison
   - Accuracy, Precision, Recall, F1 Score, and ROC-AUC
   - Bar chart comparison
   - Radar chart comparison
   - Final selected model highlight
   - Logistic Regression coefficient signals

5. Churn Prediction
   - Interactive customer input form
   - Saved model and scaler status check
   - Feature order check
   - Churn probability
   - Churn or No Churn prediction
   - Low, Medium, and High risk categories

6. Business Insights
   - EDA-based churn findings
   - Retention action matrix

## Model Metrics

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 80.3% | 66.0% | 52.9% | 58.8% | 84.6% |
| Random Forest | 78.3% | 61.6% | 48.4% | 54.2% | 82.1% |

The final selected model is Logistic Regression because it has stronger overall evaluation metrics and better interpretability for business use.

## How to Install

Open PowerShell in the project folder and run:

```powershell
python -m pip install -r requirments.txt
```

If Streamlit and the required packages are already installed, you can skip installation.

## How to Run

From the project folder:

```powershell
python -m streamlit run app.py
```

Then open this URL in your browser:

```text
http://localhost:8501
```

## Prediction Pipeline

The app follows the same preprocessing logic used during training:

1. Loads the CSV dataset.
2. Converts TotalCharges to numeric values.
3. Fills missing TotalCharges with the median.
4. Creates engineered features:
   - AvgSpend
   - TenureGroup
   - IsLongTerm
5. Encodes categorical fields using LabelEncoder-style sorted mappings.
6. Loads scaler.pkl.
7. Loads churn_model.pkl.
8. Scales the user input.
9. Sends the processed input to the saved Logistic Regression model.
10. Displays churn probability, prediction label, and risk category.

## Risk Categories

- Low Risk: below 30% churn probability
- Medium Risk: 30% to 70% churn probability
- High Risk: above 70% churn probability

## Business Insights

- Month-to-month contracts have the highest churn rate.
- Higher monthly charges increase churn risk.
- Customers with low tenure churn more frequently.
- Gender has minimal effect on churn.
- Long-term customers are more likely to stay.
- Online Security and Tech Support improve retention.

## Troubleshooting

If the app does not start, check that dependencies are installed:

```powershell
python -m pip install -r requirments.txt
```

If prediction does not work, confirm these files exist in the same folder as app.py:

```text
churn_model.pkl
scaler.pkl
WA_Fn-UseC_-Telco-Customer-Churn.csv
```

If another app is already using Streamlit's default port, run:

```powershell
python -m streamlit run app.py --server.port 8502
```

## Author

Machine Learning Internship Project - Customer Behavior Analytics and Churn Prediction Dashboard.
