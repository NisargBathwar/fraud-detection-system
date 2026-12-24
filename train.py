import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression 
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report , confusion_matrix
import joblib


df = pd.read_csv("transactions.csv" , na_values=[" " , "" , "?" , "NA"])


df["Amount"] = df["Amount"].fillna(df["Amount"].median())
df["MerchantCategory"] = df["MerchantCategory"].fillna(df["MerchantCategory"].mode()[0])
df["CustomerAge"] = df["CustomerAge"].fillna(df["CustomerAge"].median())

df["TransactionTime"] = pd.to_datetime(df["TransactionTime"], errors="coerce")
df["TransactionHour"] = df["TransactionTime"].dt.hour
df["TransactionDay"] = df["TransactionTime"].dt.day_of_week

df = df.drop(columns=["TransactionTime"])
df = df.dropna(subset=["TransactionHour", "TransactionDay"])

x = df.drop(["IsFraud" , "TransactionID" , "CustomerID"] , axis=1)
x = pd.get_dummies(x , drop_first=True)
y = df["IsFraud"]

x_train , x_test , y_train , y_test = train_test_split(x , y , test_size=0.2 , random_state=42)

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

model = LogisticRegression(class_weight="balanced" , max_iter=200 , solver="liblinear")
model.fit(x_train , y_train)
prob = model.predict_proba(x_test)[: , 1]
pred = (prob >= 0.3).astype(int)

rf_model = RandomForestClassifier(class_weight="balanced")
rf_model.fit(x_train , y_train)
rf_pred = rf_model.predict(x_test)

print(classification_report(y_test , pred))
print(confusion_matrix(y_test , pred))
print("RF" , classification_report(y_test , rf_pred))
print("RF MAT" , confusion_matrix(y_test , rf_pred))


# Save trained models and preprocessing information

joblib.dump(model, "logistic_model.pkl")
joblib.dump(rf_model, "random_forest_model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(x.columns.tolist(), "feature_columns.pkl")

print("All models and preprocessing files saved!")
