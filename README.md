# LendingClub Loan Default Prediction

A Machine Learning project focused on predicting whether a LendingClub loan will be **Fully Paid** or **Charged Off** using borrower and loan-related information.

## 1. Project Overview

The objective of this project is to develop and compare multiple machine learning classification models to predict loan defaults.

The project explores borrower financial information, performs exploratory data analysis, applies data preprocessing techniques, trains different classification algorithms, and evaluates their performance.

The main goal is to identify loans that are likely to default while comparing the strengths and weaknesses of different machine learning models.

## 2. Dataset Information

- **Dataset:** All Lending Club Loan Data
- **Source:** [Kaggle – All Lending Club Loan Data](https://www.kaggle.com/datasets/wordsforthewise/lending-club)
- **Original publisher:** wordsforthewise
- **Prepared dataset:** `lending_club_cleaned.csv`
- **Total records:** 15,411
- **Total columns:** 23

### Target Variable

The target variable is `loan_status`, which has been converted into a binary classification problem:

| Loan Status | Encoded Value |
| ----------- | ------------: |
| Fully Paid  |             0 |
| Charged Off |             1 |

### Class Distribution

| Loan Status |    Records |
| ----------- | ---------: |
| Fully Paid  |     12,439 |
| Charged Off |      2,972 |
| **Total**   | **15,411** |

Only loans with resolved outcomes are included in the prepared dataset.

## 3. Features Used

The dataset includes 21 input features covering different aspects of borrower and loan information.

Examples include:

- Loan amount and installment
- Interest rate and loan term
- LendingClub grade and sub-grade
- Employment length
- Home ownership
- Annual income
- Verification status
- Loan purpose
- Debt-to-income ratio (DTI)
- FICO credit scores
- Delinquencies and credit inquiries
- Revolving balance and utilization
- Open and total credit accounts

The `issue_d` column is retained for dataset analysis but excluded from the initial model features.

## 4. Machine Learning Models

The following models are evaluated:

1. Dummy Classifier (Baseline)
2. Logistic Regression
3. Decision Tree Classifier
4. Random Forest Classifier
5. K-Nearest Neighbors (KNN)
6. Gradient Boosting Classifier
7. Tuned Random Forest Classifier

Hyperparameter tuning is performed on the Random Forest model using RandomizedSearchCV.

## 5. Model Evaluation

The models are evaluated using the following metrics:

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC
- PR-AUC

Since the dataset is imbalanced, particular attention is given to Recall, F1-Score, and PR-AUC.

### Model Comparison

Results from the current notebook execution:

| Model               | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
| ------------------- | -------: | --------: | -----: | -------: | ------: | -----: |
| Tuned Random Forest |   0.7433 |    0.3832 | 0.5426 |   0.4492 |  0.7359 | 0.3979 |
| Logistic Regression |   0.6771 |    0.3330 | 0.6715 |   0.4452 |  0.7344 | 0.3960 |
| Gradient Boosting   |   0.8075 |    0.5046 | 0.1222 |   0.1968 |  0.7356 | 0.3866 |
| Random Forest       |   0.7814 |    0.4163 | 0.3318 |   0.3693 |  0.7302 | 0.3863 |
| KNN                 |   0.7898 |    0.4048 | 0.1906 |   0.2591 |  0.6464 | 0.2840 |
| Decision Tree       |   0.7217 |    0.2901 | 0.3061 |   0.2979 |  0.5635 | 0.2227 |
| Dummy Classifier    |   0.8071 |    0.0000 | 0.0000 |   0.0000 |  0.5000 | 0.1929 |

### Key Findings

- Tuned Random Forest achieved the highest PR-AUC and F1-Score.
- Logistic Regression achieved the highest recall, identifying a larger proportion of charged-off loans.
- The Dummy Classifier achieved approximately 80.7% accuracy despite detecting no charged-off loans.
- Accuracy alone is therefore not a reliable measure of model performance for this imbalanced dataset.

The tuned Random Forest and Logistic Regression produced very similar PR-AUC scores, so the preferred model depends on the importance of detecting defaults versus avoiding false alarms.

## 6. Feature Importance

Feature importance analysis was performed using the tuned Random Forest model.

The five most important features in the current run were:

1. Interest Rate (`int_rate`)
2. Debt-to-Income Ratio (`dti`)
3. Revolving Utilization (`revol_util`)
4. Annual Income (`annual_inc`)
5. Revolving Balance (`revol_bal`)

These features provide useful predictive information, but feature importance does not establish causation.

## 7. Technologies and Libraries

The project uses:

- Python 3.12
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- SciPy
- Joblib
- Jupyter Notebook

See `requirements.txt` for the dependency versions.

## 8. Project Structure

```text
LendingClub_ML_Project/
│
├── Dataset/
│   └── lending_club_cleaned.csv
│
├── Code/
│   └── LendingClub_ML_Project.ipynb
│
├── Results/
│   ├── model_comparison.csv
│   ├── feature_importance.csv
│   ├── confusion_matrix.png
│   └── feature_importance.png
│
├── Report/
│   └── LendingClub_Project_Report.pdf
│
├── Presentation/
│   └── LendingClub_Project_Presentation.pptx
│
├── requirements.txt
├── README.md
└── .gitignore
```

## 9. Installation and Setup

### Prerequisites

- Python 3.12
- Visual Studio Code or Jupyter Notebook
- Git (optional)

### Step 1: Clone the repository

```bash
git clone <repository-url>
cd LendingClub_ML_Project
```

### Step 2: Create a virtual environment

```bash
python -m venv .venv
```

### Step 3: Activate the environment

**Windows PowerShell:**

```powershell
.venv\Scripts\Activate.ps1
```

### Step 4: Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Step 5: Add the dataset

Place `lending_club_cleaned.csv` inside the `Dataset` folder.

The notebook expects the following relative path:

```text
../Dataset/lending_club_cleaned.csv
```

### Step 6: Run the notebook

Open:

`Code/LendingClub_ML_Project.ipynb`

Select the Python 3.12 virtual environment as your Jupyter kernel and run all cells from beginning to end.

Generated evaluation results and visualizations are saved in the `Results` folder.

## 10. Limitations

- The dataset contains a selected sample of LendingClub loan records.
- The class distribution is imbalanced.
- Results may not generalize to other lenders, populations, or time periods.
- Features such as interest rate and LendingClub grade already reflect the lender's underwriting decisions.
- Feature importance represents predictive usefulness, not a causal relationship.
- This project is intended for academic and educational purposes and is not a production credit-scoring system.

## 11. Project Purpose

This project demonstrates the application of the machine learning workflow to a real-world binary classification problem, including data understanding, exploratory analysis, preprocessing, model development, evaluation, hyperparameter tuning, and model comparison.
