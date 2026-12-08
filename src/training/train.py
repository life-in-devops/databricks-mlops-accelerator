import mlflow
import pandas as pd

from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier

from mlflow.models.signature import infer_signature

EXPERIMENT_PATH = "/Users/mlopsforge@gmail.com/databricks-mlops-accelerator"
MODEL_NAME = "adb_mlops_dev.mlops.iris_classifier"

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
    mlflow.log_param("n_estimators", 100)
    mlflow.log_param("random_state", 42)

    # Generate model signature
    predictions = model.predict(X)

    input_example = pd.DataFrame(
        X[:5],
        columns=[
            "sepal_length",
            "sepal_width",
            "petal_length",
            "petal_width"
        ]
    )

    signature = infer_signature(
        X,
        predictions
    )

    print(f"Registering model: {MODEL_NAME}")

    model_info = mlflow.sklearn.log_model(
        sk_model=model,
        artifact_path="model",
        signature=signature,
        input_example=input_example
    )

    mlflow.register_model(
        model_info.model_uri,
        MODEL_NAME
    )

    print(f"Accuracy: {accuracy}")

print("Training complete")