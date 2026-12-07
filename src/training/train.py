import mlflow
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier

EXPERIMENT_PATH = "/Users/mlopsforge@gmail.com/databricks-mlops-accelerator"

mlflow.set_experiment(EXPERIMENT_PATH)

print("Loading dataset...")

X, y = load_iris(return_X_y=True)

with mlflow.start_run():

    print("Training model...")

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    model.fit(X, y)

    accuracy = model.score(X, y)

    mlflow.log_metric("accuracy", accuracy)

    mlflow.sklearn.log_model(
        sk_model=model,
        artifact_path="model"
    )

    print(f"Accuracy: {accuracy}")

print("Training complete")