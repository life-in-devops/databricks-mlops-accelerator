"""Basic Dev endpoint smoke test."""
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import DataframeSplitInput

def main():
    result = WorkspaceClient().serving_endpoints.query(
        name="iris-serving-endpoint-dev",
        dataframe_split=DataframeSplitInput(
            columns=["sepal_length", "sepal_width", "petal_length", "petal_width"],
            data=[[5.1, 3.5, 1.4, 0.2]],
        ),
    )
    if result.predictions is None or len(result.predictions) != 1:
        raise RuntimeError("Unexpected inference response")

if __name__ == "__main__":
    main()
