import pandas as pd

def load_dataset(path: str) -> pd.DataFrame:
    if path.endswith(".xlsx"):
        return pd.read_excel(path)
    else:
        return pd.read_csv(path)