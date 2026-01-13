import pandas as pd
import joblib
from pathlib import Path
from datetime import datetime, timedelta

MODELS_DIR = Path("backend/models")
DATA_DIR = Path("backend/data")

def forecast_future(product_name: str, steps: int = 14, start_date: str = None):
    """
    Forecast next `steps` days starting from `start_date` (or today if None)
    using trained model.
    Returns list of dicts with keys: Date, Product, Predicted Quantity
    """
    model_file = MODELS_DIR / f"{product_name.replace(' ','_')}.joblib"
    csv_file = DATA_DIR / f"{product_name.replace(' ','_')}.csv"

    if not model_file.exists():
        raise FileNotFoundError(f"Model for '{product_name}' not found.")
    if not csv_file.exists():
        raise FileNotFoundError(f"CSV for '{product_name}' not found.")

    model = joblib.load(model_file)
    df = pd.read_csv(csv_file)
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date')

    if start_date:
        start_dt = pd.to_datetime(start_date)
    else:
        start_dt = pd.Timestamp.today()

    history = list(df['Quantity_Sold'].tail(7))
    if len(history) < 7:
        history = [history[0]]*(7 - len(history)) + history

    last_price = df['Price'].iloc[-1]
    last_store = df['Store_ID'].iloc[-1]

    forecast_rows = []

    for i in range(1, steps + 1):
        next_date = start_dt + timedelta(days=i)

        lag_1 = history[-1]
        lag_7 = history[0]

        features = pd.DataFrame([{
            'Price': last_price,
            'Store_ID': last_store,
            'lag_1': lag_1,
            'lag_7': lag_7
        }])

        pred = model.predict(features)[0]

        forecast_rows.append({
            'Date': next_date.strftime('%Y-%m-%d'),
            'Product': product_name,
            'Predicted Quantity': float(pred)
        })

        history.append(pred)
        if len(history) > 7:
            history.pop(0)

    return forecast_rows
