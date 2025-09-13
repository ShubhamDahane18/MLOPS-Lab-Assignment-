import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_iris
from mlflow.tracking import MlflowClient



X, y = load_iris(return_X_y=True)
print("Data loaded successfully.")
print(f"Features shape: {X.shape}, Target shape: {y.shape}")
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
print("Data split into training and test sets.")
print(f"Training set shape: {X_train.shape}, Test set shape: {X_test.shape}")

model = RandomForestClassifier(n_estimators=100, random_state=42)

model.fit(X_train, y_train)

with mlflow.start_run() as run:
    
    # Log model
    mlflow.sklearn.log_model(model, "iris_model")
    
    # Log parameters
    mlflow.log_param("n_estimators", model.n_estimators)
    # mlflow.log_param("n_estimators", 100)
    accuracy = model.score(X_test, y_test)
    mlflow.log_metric("accuracy", accuracy)
    
    print(f"Model trained and logged with accuracy: {accuracy:.4f}")
    print(f"Logged model in run_id: {run.info.run_id}")
    


client = MlflowClient()
run_id = run.info.run_id
model_uri = f"runs:/{run_id}/iris_model"
model_name = "IrisRFModel"

# Register the model
model_details = mlflow.register_model(model_uri=model_uri, name=model_name)
print(f"Model registered with name: {model_details.name} and Version: {model_details.version}")

client.transition_model_version_stage(
    name=model_name,
    version=model_details.version,
    stage="Staging"
)

print(f"Model transitioned to staging with version: {model_details.version}")

# Save the model locally
# mlflow.sklearn.save_model(model, "iris_model_local")
save_path = f"iris_model_local_v{model_details.version}"
mlflow.sklearn.save_model(model, save_path)


model_uri = "models:/IrisRFModel/Staging"
loaded_model = mlflow.sklearn.load_model(model_uri)

preds = loaded_model.predict(X_test)
print(f"Predictions made on test set: {preds[:5]}")
