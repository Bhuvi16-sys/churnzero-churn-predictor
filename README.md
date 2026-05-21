# ChurnZero Customer Churn Predictor (Hackathon Submission)

This repository contains a reproducible machine learning pipeline designed to predict customer churn using modern preprocessing, custom feature engineering, imbalanced class handling, and financial threshold optimization.

## Project Structure

```text
├── data/
│   ├── ChurnZero_dataset_v1.csv         # Training Dataset
│   ├── ChurnZero_Test_v1.csv            # Unseen Testing Dataset (2,026 rows)
│   └── .gitkeep
├── src/
│   ├── config.py                        # Path management, random state, and global configuration
│   ├── features.py                      # Custom Scikit-Learn feature engineering estimators
│   └── modeling.py                      # Training, evaluation, hyperparameter tuning, and cost-optimization logic
├── notebooks/
│   └── master_pipeline.ipynb            # Jupyter Notebook containing the full execution pipeline
├── requirements.txt                     # Declared Python dependencies
├── ChurnZero_Antigravity_Predictions.csv # Generated predictions on the unseen test set
└── README.md                            # Documentation
```

## Setup & Reproducibility Instructions

### 1. Install Dependencies
Ensure you have Python installed, then install all project requirements:
```bash
pip install -r requirements.txt
```

### 2. Run the Master Pipeline
Open and execute the Jupyter Notebook located at:
`notebooks/master_pipeline.ipynb`

Executing the notebook will:
1. Load and clean the training dataset.
2. Build and fit the unified preprocessing pipeline (featuring custom estimators, `TargetEncoder` for categorical variables, and `StandardScaler` for numeric variables).
3. Train `XGBClassifier` and `RandomForestClassifier` with balanced class weights/scale weights.
4. Run an automated hyperparameter optimization search using **Optuna**.
5. Perform financial business cost threshold optimization to find the decision threshold that minimizes loss (using ₹40,000 False Negative and ₹500 False Positive penalty matrix).
6. Clean and transform the unseen test dataset (`data/ChurnZero_Test_v1.csv`) through the fitted pipeline.
7. Output the final binary predictions and probabilities to `ChurnZero_Antigravity_Predictions.csv`.

## Core Features & Pipeline Components

### 1. Custom Transformers (`src/features.py`)
* **`FrustrationScoreTransformer`**: Calculates $(\text{total\_complaints} \times \text{escalation\_count}) + \text{unresolved\_complaint\_count}$.
* **`BalanceDrainTransformer`**: Flagging accounts experiencing a balance decline $> 10\%$.
* **`DigitalDecayTransformer`**: Measuring low engagement as $\frac{\text{last\_login\_days}}{\text{total\_digital\_logins} + 1}$.

### 2. Business Cost Optimizer
Searches the decision threshold space ($0.01$ to $0.99$) to find the probability threshold that minimizes operational financial costs, optimizing for the highly asymmetric business penalty profile of Customer Churn.
