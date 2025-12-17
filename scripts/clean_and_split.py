import os
import pandas as pd

RAW_PATH = "data/raw/solar.csv"
OUT_DIR = "data/processed"

TIME_COL = "DATE_TIME"
TARGET = "AC_POWER"

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    df = pd.read_csv(RAW_PATH)
    if "SOURCE_KEY" in df.columns:
        df["SOURCE_KEY"] = df["SOURCE_KEY"].astype(str).str.strip().str.lower()

    df[TIME_COL] = pd.to_datetime(df[TIME_COL], format="%d-%m-%Y %H:%M", errors="coerce")
    df = df.dropna(subset=[TIME_COL])


    for col in ["DC_POWER", "AC_POWER"]:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    for col in ["DAILY_YIELD", "TOTAL_YIELD"]:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())

    
    for col in ["DC_POWER", "AC_POWER"]:
        if col in df.columns:
            df = df[df[col] >= 0]

    
    df = df.sort_values(TIME_COL).reset_index(drop=True)

    
    n = len(df)
    train_end = int(n * 0.35)
    val_end = int(n * 0.70)

    train = df.iloc[:train_end]
    validate = df.iloc[train_end:val_end]
    test = df.iloc[val_end:]

    train.to_csv(os.path.join(OUT_DIR, "train.csv"), index=False)
    validate.to_csv(os.path.join(OUT_DIR, "validate.csv"), index=False)
    test.to_csv(os.path.join(OUT_DIR, "test.csv"), index=False)

    print("Saved splits:")
    print(f"  train.csv     rows={len(train)}  time={train[TIME_COL].min()} -> {train[TIME_COL].max()}")
    print(f"  validate.csv  rows={len(validate)}  time={validate[TIME_COL].min()} -> {validate[TIME_COL].max()}")
    print(f"  test.csv      rows={len(test)}  time={test[TIME_COL].min()} -> {test[TIME_COL].max()}")

if __name__ == "__main__":
    main()
