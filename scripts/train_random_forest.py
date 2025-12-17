import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import mlflow
import mlflow.sklearn
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from common import load_raw_splits, make_pipeline

EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "solar-power-models")

def eval_and_log(y_true, y_pred, prefix):
    mse = mean_squared_error(y_true, y_pred)
    rmse = mse ** 0.5
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    mlflow.log_metric(f"{prefix}_rmse", rmse)
    mlflow.log_metric(f"{prefix}_mae", mae)
    mlflow.log_metric(f"{prefix}_r2", r2)
    return rmse, mae, r2

def main():
    mlflow.set_experiment(EXPERIMENT_NAME)

    X_train, y_train, X_val, y_val, X_test, y_test = load_raw_splits()

    params = {
        "n_estimators": 300,
        "max_depth": None,
        "min_samples_split": 2,
        "min_samples_leaf": 1,
        "random_state": 42,
        "n_jobs": -1,
    }

    with mlflow.start_run(run_name="RandomForest_sklearn"):
        mlflow.log_params(params)

        base_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        model, cat_cols, num_cols = make_pipeline(base_model, X_train)
        mlflow.log_param("categorical_cols", ",".join(cat_cols))
        mlflow.log_param("numeric_cols", ",".join(num_cols))

        model.fit(X_train, y_train)

        val_pred = model.predict(X_val)
        test_pred = model.predict(X_test)

        eval_and_log(y_val, val_pred, "val")
        eval_and_log(y_test, test_pred, "test")

        residuals = y_test - test_pred
        plt.figure()
        plt.hist(residuals, bins=50)
        plt.title("RandomForest Residuals (Test)")
        plt.xlabel("Residual")
        plt.ylabel("Count")
        plt.tight_layout()
        plt.savefig("rf_residuals.png")
        mlflow.log_artifact("rf_residuals.png")

        mlflow.sklearn.log_model(model, name="model")  # (mlflow 3.x prefers name=)
        print("Logged RandomForest run to MLflow.")

if __name__ == "__main__":
    main()
