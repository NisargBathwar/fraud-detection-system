# Fraud Detection System

A Machine Learning project that predicts whether a financial transaction is **Fraud** or **Legitimate** using Python and Scikit-learn.

## Features

- Data preprocessing and cleaning
- Handles imbalanced datasets using class weights
- Logistic Regression model
- Random Forest model
- Single transaction prediction
- Batch transaction prediction
- REST API using FastAPI

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- FastAPI
- Uvicorn
- Joblib

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Check API status |
| POST | `/predict` | Predict a single transaction |
| POST | `/predict-batch` | Predict multiple transactions |

## How to Run

1. Clone the repository:

   `git clone https://github.com/NisargBathwar/fraud-detection-system.git`

2. Open the project folder:

   `cd fraud-detection-system`

3. Install dependencies:

   `pip install pandas numpy scikit-learn fastapi uvicorn joblib`

4. Start the API:

   `uvicorn main:app --reload`

5. Open API documentation:

   `http://127.0.0.1:8000/docs`

## Machine Learning Models

- **Logistic Regression**
- **Random Forest Classifier**

Both models are trained to classify transactions into Fraud (1) or Legitimate (0).

## Not Included

The following parts of the assessment were not completed:

- ROC-AUC and PR-AUC evaluation
- Automated tests (pytest)
- Exploratory data analysis: basic checks (fraud percentage, missing values, distributions) were done informally during development, but no EDA script or notebook is included in this repository
- Model drift monitoring and retraining plan

## AI Assistance Disclosure

I used AI assistance (Claude) for:

- generating the synthetic dataset (`generate_data.py`)
- the Joblib model saving and loading code

I did not implement automated tests (pytest) or ROC-AUC / PR-AUC evaluation. I reviewed the generated code and can explain how it works.

## Author

**Nisarg Bathwar**
GitHub: [NisargBathwar](https://github.com/NisargBathwar)
