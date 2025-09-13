# airflow_ml_dag.py
from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime, timedelta
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib
import os

# Default args
default_args = {
    'owner': 'airflow',
    'depends_on_past': False,
    'start_date': datetime(2025, 9, 13),
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

# DAG definition
dag = DAG(
    'ml_pipeline',
    default_args=default_args,
    description='ML Pipeline: Preprocessing + Training',
    schedule_interval='@daily',
    catchup=False,
)

# Step 1: Data Ingestion
def ingest_data():
    X, y = load_iris(return_X_y=True)
    os.makedirs('/tmp/airflow_ml', exist_ok=True)
    joblib.dump((X, y), '/tmp/airflow_ml/data.pkl')
    print("Data ingested.")

ingest_task = PythonOperator(
    task_id='ingest_data',
    python_callable=ingest_data,
    dag=dag,
)

# Step 2: Preprocessing
def preprocess_data():
    X, y = joblib.load('/tmp/airflow_ml/data.pkl')
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    joblib.dump((X_scaled, y), '/tmp/airflow_ml/preprocessed_data.pkl')
    print("Data preprocessed.")

preprocess_task = PythonOperator(
    task_id='preprocess_data',
    python_callable=preprocess_data,
    dag=dag,
)

# Step 3: Train Model
def train_model():
    X_scaled, y = joblib.load('/tmp/airflow_ml/preprocessed_data.pkl')
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier()
    model.fit(X_train, y_train)
    joblib.dump(model, '/tmp/airflow_ml/model.pkl')
    print("Model trained.")

train_task = PythonOperator(
    task_id='train_model',
    python_callable=train_model,
    dag=dag,
)

# Step 4: Evaluate Model
def evaluate_model():
    X_scaled, y = joblib.load('/tmp/airflow_ml/preprocessed_data.pkl')
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
    model = joblib.load('/tmp/airflow_ml/model.pkl')
    acc = accuracy_score(y_test, model.predict(X_test))
    print(f"Model Accuracy: {acc:.4f}")

evaluate_task = PythonOperator(
    task_id='evaluate_model',
    python_callable=evaluate_model,
    dag=dag,
)

# DAG dependencies
ingest_task >> preprocess_task >> train_task >> evaluate_task
