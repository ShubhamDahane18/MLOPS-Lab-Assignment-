# # from prefect import flow, task
# # from sklearn.datasets import load_iris
# # from sklearn.model_selection import train_test_split
# # from sklearn.preprocessing import StandardScaler
# # from sklearn.ensemble import RandomForestClassifier
# # from sklearn.metrics import accuracy_score
# # import joblib
# # import os

# # # Step 1: Data Ingestion
# # @task
# # def ingest_data():
# #     X, y = load_iris(return_X_y=True)
# #     os.makedirs('./prefect_ml', exist_ok=True)
# #     joblib.dump((X, y), './prefect_ml/data.pkl')
# #     print("Data ingested.")
# #     return './prefect_ml/data.pkl'

# # # Step 2: Preprocessing
# # @task
# # def preprocess_data(data_path):
# #     X, y = joblib.load(data_path)
# #     scaler = StandardScaler()
# #     X_scaled = scaler.fit_transform(X)
# #     preprocessed_path = './prefect_ml/preprocessed_data.pkl'
# #     joblib.dump((X_scaled, y), preprocessed_path)
# #     print("Data preprocessed.")
# #     return preprocessed_path

# # # Step 3: Train Model
# # @task
# # def train_model(preprocessed_path):
# #     X_scaled, y = joblib.load(preprocessed_path)
# #     X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
# #     model = RandomForestClassifier()
# #     model.fit(X_train, y_train)
# #     model_path = './prefect_ml/model.pkl'
# #     joblib.dump(model, model_path)
# #     print("Model trained.")
# #     return model_path

# # # Step 4: Evaluate Model
# # @task
# # def evaluate_model(model_path, preprocessed_path):
# #     X_scaled, y = joblib.load(preprocessed_path)
# #     X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
# #     model = joblib.load(model_path)
# #     acc = accuracy_score(y_test, model.predict(X_test))
# #     print(f"Model Accuracy: {acc:.4f}")

# # # Flow definition
# # @flow(name="ML Pipeline Flow")
# # def ml_pipeline():
# #     data_path = ingest_data()
# #     preprocessed_path = preprocess_data(data_path)
# #     model_path = train_model(preprocessed_path)
# #     evaluate_model(model_path, preprocessed_path)

# # # Entry point
# # if __name__ == "__main__":
# #     ml_pipeline()


# from prefect import flow, task
# from prefect.deployments import Deployment
# from prefect.server.schemas.schedules import IntervalSchedule
# from datetime import timedelta
# from sklearn.datasets import load_iris
# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import StandardScaler
# from sklearn.ensemble import RandomForestClassifier
# from sklearn.metrics import accuracy_score
# import joblib
# import os

# # -----------------------------
# # Step 1: Data Ingestion
# # -----------------------------
# @task
# def ingest_data():
#     X, y = load_iris(return_X_y=True)
#     os.makedirs('./prefect_ml', exist_ok=True)
#     joblib.dump((X, y), './prefect_ml/data.pkl')
#     print("Data ingested.")
#     return './prefect_ml/data.pkl'

# # -----------------------------
# # Step 2: Preprocessing
# # -----------------------------
# @task
# def preprocess_data(data_path):
#     X, y = joblib.load(data_path)
#     scaler = StandardScaler()
#     X_scaled = scaler.fit_transform(X)
#     preprocessed_path = './prefect_ml/preprocessed_data.pkl'
#     joblib.dump((X_scaled, y), preprocessed_path)
#     print("Data preprocessed.")
#     return preprocessed_path

# # -----------------------------
# # Step 3: Train Model
# # -----------------------------
# @task
# def train_model(preprocessed_path):
#     X_scaled, y = joblib.load(preprocessed_path)
#     X_train, X_test, y_train, y_test = train_test_split(
#         X_scaled, y, test_size=0.2, random_state=42
#     )
#     model = RandomForestClassifier()
#     model.fit(X_train, y_train)
#     model_path = './prefect_ml/model.pkl'
#     joblib.dump(model, model_path)
#     print("Model trained.")
#     return model_path

# # -----------------------------
# # Step 4: Evaluate Model
# # -----------------------------
# @task
# def evaluate_model(model_path, preprocessed_path):
#     X_scaled, y = joblib.load(preprocessed_path)
#     X_train, X_test, y_train, y_test = train_test_split(
#         X_scaled, y, test_size=0.2, random_state=42
#     )
#     model = joblib.load(model_path)
#     acc = accuracy_score(y_test, model.predict(X_test))
#     print(f"Model Accuracy: {acc:.4f}")
#     return acc

# # -----------------------------
# # Flow Definition
# # -----------------------------
# @flow(name="ML Pipeline Flow")
# def ml_pipeline():
#     data_path = ingest_data()
#     preprocessed_path = preprocess_data(data_path)
#     model_path = train_model(preprocessed_path)
#     acc = evaluate_model(model_path, preprocessed_path)
#     return acc

# # -----------------------------
# # Deployment for Persistent Execution
# # -----------------------------
# if __name__ == "__main__":
#     # Build deployment with daily schedule (optional)
#     deployment = Deployment.build_from_flow(
#         flow=ml_pipeline,
#         name="ml_pipeline_deployment",
#         schedule=IntervalSchedule(interval=timedelta(days=1)),  # change or remove if no schedule
#         work_queue_name="default"  # the queue your agent will listen to
#     )
#     deployment.apply()  # registers deployment on Prefect server

#     # Run immediately if you want
#     ml_pipeline()

from prefect import flow, task
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib
import os

# -----------------------------
# Step 1: Data Ingestion
# -----------------------------
@task
def ingest_data():
    X, y = load_iris(return_X_y=True)
    os.makedirs('./prefect_ml', exist_ok=True)
    joblib.dump((X, y), './prefect_ml/data.pkl')
    print("Data ingested.")
    return './prefect_ml/data.pkl'

# -----------------------------
# Step 2: Preprocessing
# -----------------------------
@task
def preprocess_data(data_path):
    X, y = joblib.load(data_path)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    preprocessed_path = './prefect_ml/preprocessed_data.pkl'
    joblib.dump((X_scaled, y), preprocessed_path)
    print("Data preprocessed.")
    return preprocessed_path

# -----------------------------
# Step 3: Train Model
# -----------------------------
@task
def train_model(preprocessed_path):
    X_scaled, y = joblib.load(preprocessed_path)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )
    model = RandomForestClassifier()
    model.fit(X_train, y_train)
    model_path = './prefect_ml/model.pkl'
    joblib.dump(model, model_path)
    print("Model trained.")
    return model_path

# -----------------------------
# Step 4: Evaluate Model
# -----------------------------
@task
def evaluate_model(model_path, preprocessed_path):
    X_scaled, y = joblib.load(preprocessed_path)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )
    model = joblib.load(model_path)
    acc = accuracy_score(y_test, model.predict(X_test))
    print(f"Model Accuracy: {acc:.4f}")
    return acc

# -----------------------------
# Flow Definition
# -----------------------------
@flow(name="ML Pipeline Flow")
def ml_pipeline():
    data_path = ingest_data()
    preprocessed_path = preprocess_data(data_path)
    model_path = train_model(preprocessed_path)
    acc = evaluate_model(model_path, preprocessed_path)
    return acc

# -----------------------------
# Main Entry
# -----------------------------
if __name__ == "__main__":
    # Simply run the flow locally
    ml_pipeline()
