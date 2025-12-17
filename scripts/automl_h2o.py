import pandas as pd
import h2o
from h2o.automl import H2OAutoML

TRAIN_PATH = "data/processed/train.csv"
LEADERBOARD_OUT = "data/processed/h2o_leaderboard.csv"

TARGET = "AC_POWER"
TIME_COL = "DATE_TIME"

def main():
    h2o.init()
    train_df = pd.read_csv(TRAIN_PATH)
    if TIME_COL in train_df.columns:
        train_df[TIME_COL] = pd.to_datetime(train_df[TIME_COL], errors="coerce")

    train_h2o = h2o.H2OFrame(train_df)
    y = TARGET
    x = [c for c in train_h2o.columns if c not in [y, TIME_COL]]

    train_h2o[y] = train_h2o[y].asnumeric()

    aml = H2OAutoML(
        max_runtime_secs=600,   
        seed=42,
        sort_metric="RMSE"
    )
    aml.train(x=x, y=y, training_frame=train_h2o)

    lb = aml.leaderboard.as_data_frame()
    print("\n=== TOP 10 H2O AutoML Leaderboard (by RMSE) ===")
    print(lb.head(10))

    lb.to_csv(LEADERBOARD_OUT, index=False)
    print(f"\nSaved leaderboard to: {LEADERBOARD_OUT}")


    top3 = lb.head(3)[["model_id", "rmse"]]
    print("\n=== TOP 3 Models ===")
    print(top3.to_string(index=False))

if __name__ == "__main__":
    main()
