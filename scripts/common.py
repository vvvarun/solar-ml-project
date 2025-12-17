import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

TIME_COL = "DATE_TIME"
TARGET = "AC_POWER"

def load_raw_splits():
    train = pd.read_csv("data/processed/train.csv")
    val = pd.read_csv("data/processed/validate.csv")
    test = pd.read_csv("data/processed/test.csv")

    # Parse datetime if present (not used as a model feature)
    for df in (train, val, test):
        if TIME_COL in df.columns:
            df[TIME_COL] = pd.to_datetime(df[TIME_COL], errors="coerce")

    drop_cols = [TARGET]
    if TIME_COL in train.columns:
        drop_cols.append(TIME_COL)

    X_train = train.drop(columns=drop_cols, errors="ignore")
    y_train = train[TARGET]

    X_val = val.drop(columns=drop_cols, errors="ignore")
    y_val = val[TARGET]

    X_test = test.drop(columns=drop_cols, errors="ignore")
    y_test = test[TARGET]

    return X_train, y_train, X_val, y_val, X_test, y_test

def build_preprocessor(X_train: pd.DataFrame):
    # Identify categorical vs numeric columns
    cat_cols = [c for c in X_train.columns if X_train[c].dtype == "object"]
    num_cols = [c for c in X_train.columns if c not in cat_cols]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("num", "passthrough", num_cols),
        ]
    )
    return preprocessor, cat_cols, num_cols

def make_pipeline(model, X_train: pd.DataFrame):
    preprocessor, cat_cols, num_cols = build_preprocessor(X_train)
    pipe = Pipeline(steps=[
        ("prep", preprocessor),
        ("model", model),
    ])
    return pipe, cat_cols, num_cols
