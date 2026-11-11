#Load local WDBC and Spambase CSV files for leakage benchmark
from pathlib import Path
import pandas as pd


DATA_DIR=Path(__file__).resolve().parent/"data"
WDBC_CSV=DATA_DIR/"breast_cancer_wisconsin"/"data.csv"
SPAMBASE_CSV=DATA_DIR/"spambase"/"spambase_updated.csv"


def load_wdbc(csv_path=WDBC_CSV):
    #return features, diagnosis labels (B/M), and original record IDs
    data=pd.read_csv(csv_path)
    y=data["diagnosis"]
    row_ids=data["id"].rename("row_id")

    X=data.drop(columns=["id", "diagnosis"])
    #the supplied Kaggle CSV has an empty trailing export column
    if "Unnamed: 32" in X.columns and X["Unnamed: 32"].isna().all():
        X=X.drop(columns="Unnamed: 32")
    return X, y, row_ids


def load_spambase(csv_path=SPAMBASE_CSV):
    #return features, spam labels (0/1), and zero-based CSV row positions
    data=pd.read_csv(csv_path)
    X=data.drop(columns="spam")
    y=data["spam"]
    row_ids=pd.Series(range(len(data)), index=data.index, name="row_id")

    return X, y, row_ids
