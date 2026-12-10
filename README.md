# E-Commerce Customer Churn Prediction
### An End-to-End Machine Learning Project for Customer Analytics and Churn Prediction
---
## Overview
Customer churn is one of the major challenges faced by e-commerce businesses. Understanding customer behavior and identifying potential churners can help businesses improve customer retention and make data-driven decisions.

This project focuses on analyzing e-commerce customer data, identifying patterns associated with churn, and developing machine learning models to predict customer churn.

An interactive **Streamlit Dashboard** is also developed to visualize customer insights and perform real-time churn predictions.

## Project Objectives
- Perform data cleaning and exploratory data analysis (EDA).
- Analyze customer engagement and purchasing behavior.
- Identify patterns associated with customer churn.
- Apply feature engineering and data preprocessing.
- Build and evaluate machine learning classification models.
- Develop an interactive dashboard for customer analytics and churn prediction.

## Dataset Information
- **Total Records:** 50,000
- **Total Features:** 25
- **Target Variable:** `Churned`
- **Target Classes:**
  - `0` – Customer Retained
  - `1` – Customer Churned

The dataset includes customer demographics, membership details, purchasing patterns, engagement metrics, payment behavior, and customer service interactions.

## Technologies & Tools
| Category | Tools & Technologies |
|---|---|
| Programming Language | Python |
| Data Analysis | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn, Plotly |
| Machine Learning | Scikit-learn |
| Dashboard Development | Streamlit |
| Development Environment | Jupyter Notebook, VS Code |
| Version Control | Git, GitHub |
| Model Serialization | Pickle, Git LFS |

## Project Workflow
### 1. Data Inspection & Exploratory Data Analysis
- Inspected dataset structure and data types.
- Checked missing values and duplicate records.
- Analyzed numerical and categorical variables.
- Visualized customer churn distribution.
- Explored customer engagement and purchasing patterns.
- Examined relationships between customer attributes and churn.

### 2. Machine Learning & Feature Engineering
- Prepared input features and target variable.
- Performed training and testing data splitting.
- Applied preprocessing to numerical and categorical features.
- Implemented feature engineering techniques.
- Trained classification models.

### 3. Model Evaluation
The following machine learning algorithms were implemented and evaluated:

- Logistic Regression
- Random Forest Classifier

**Evaluation Metrics:**
- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC
- Confusion Matrix
- ROC Curve

The selected model was saved and integrated into the Streamlit application.

## Key Insights
- Churned customers generally showed lower login frequency.
- Lower session duration and fewer pages per session were associated with churn.
- Higher cart abandonment was observed among churned customers.
- Longer periods since the last purchase were associated with increased churn.
- Customer engagement and purchasing behavior showed differences between retained and churned customers.

## Interactive Streamlit Dashboard
The project includes an interactive dashboard with three main sections:

### 1. Churn Overview
- Total customer count.
- Churned and retained customer statistics.
- Overall churn rate.
- Churn distribution visualizations.
- Country-wise churn analysis.

### 2. Customer Insights
- Customer engagement analysis.
- Purchasing behavior visualization.
- Feature comparisons.
- Customer behavior summaries.

### 3. Churn Prediction
- Interactive customer input form.
- Machine learning-based churn prediction.
- Predicted churn probability.
- Customer retention classification.

## Dashboard Preview
### Churn Overview
![Churn Overview](outputs/Churn%20overview.png)

### Customer Insights
![Customer Insights](outputs/Customer%20Insights.png)

## Project Structure
```text
E-Commerce-Churn-Prediction/
│
├── data/
│   └── ecommerce_customer_churn_dataset.csv
│
├── models/
│   ├── best_churn_model.pkl
│   ├── logistic_model.pkl
│   └── random_forest_model.pkl
│
├── Notebook/
│   ├── 1. Data Inspection.ipynb
│   ├── 2. ML & Feature Engineering.ipynb
│   └── 3. Model Evaluation.ipynb
│
├── outputs/
│   ├── Churn overview.png
│   └── Customer Insights.png
│
├── app.py
├── requirements.txt
├── .gitignore
├── .gitattributes
└── README.md
```

## Installation & Setup

### Prerequisites
- Python 3.10 or above
- Git
- VS Code or Jupyter Notebook

### Step 1: Clone the Repository
```bash
git clone https://github.com/Ritz2006/E-Commerce-Churn-Prediction.git
```

### Step 2: Navigate to the Project Directory
```bash
cd E-Commerce-Churn-Prediction
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Run the Application
```bash
streamlit run app.py
```

The interactive dashboard will open in your default web browser.

## Future Enhancements
- Hyperparameter tuning and model optimization.
- Explainable AI using SHAP.
- Advanced customer segmentation.
- Churn risk categorization.
- Personalized customer retention recommendations.
- Cloud-based application deployment.
---

**If you find this project interesting, feel free to explore the repository!**
