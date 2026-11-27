import mlflow

def log_results(
    confidence,
    sentiment
):

    mlflow.set_experiment(
        "Financial_News_AI"
    )

    with mlflow.start_run():

        mlflow.log_metric(
            "confidence",
            confidence
        )

        mlflow.log_param(
            "sentiment",
            sentiment
        )