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

## Author

**Nisarg Bathwar**

GitHub: [NisargBathwar](https://github.com/NisargBathwar)
