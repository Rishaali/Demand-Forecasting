import pandas as pd
from pathlib import Path

def read_csv(path: str) -> pd.DataFrame:
    """
    Read CSV file and parse the 'Date' column if it exists.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")
    
    df = pd.read_csv(path)
    
    date_col = None
    for col in df.columns:
        if 'date' in col.lower():
            date_col = col
            break
    
    if date_col:
        df[date_col] = pd.to_datetime(df[date_col])
    
    return df

def preprocess_csv(df: pd.DataFrame) -> pd.DataFrame:
    """
    Basic preprocessing: keep numeric columns + date column (if exists).
    Drops non-numeric columns except 'date'.
    """
    numeric_cols = df.select_dtypes(include='number').columns.tolist()
    
    date_col = None
    for col in df.columns:
        if 'date' in col.lower():
            date_col = col
            break
    
    if date_col:
        numeric_cols = [date_col] + [c for c in numeric_cols if c != date_col]
    
    return df[numeric_cols]
