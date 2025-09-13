from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

# ---------- Tasks ----------
def preprocess_data():
    
    df = pd.read_csv("iris.csv")   
    df = df.dropna()  
    df.to_csv("iris_processed.csv", index=False)   

def train_model():
    # Load preprocessed data
    df = pd.read_csv("iris_processed.csv")
    X = df.drop("label", axis=1)
    y = df["label"]

    # Train/Test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    # Train model
    model = RandomForestClassifier()
    model.fit(X_train, y_train)
    score = model.score(X_test, y_test)

    # Save trained model in current directory
    joblib.dump(model, "iris_model.pkl")
    print(f"✅ Model trained. Accuracy: {score:.2f}")

# ---------- DAG ----------
with DAG(
    "iris_ml_pipeline",
    start_date=datetime(2025, 1, 1),
    schedule_interval="@daily",   # runs once per day
    catchup=False,
) as dag:

    preprocess = PythonOperator(
        task_id="preprocess_data",
        python_callable=preprocess_data,
    )

    train = PythonOperator(
        task_id="train_model",
        python_callable=train_model,
    )

    # Task order: preprocess -> train
    preprocess >> train
