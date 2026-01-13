import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from pathlib import Path
import joblib

MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)

def process_and_train(csv_file_path: str, model_name: str):
    # Load CSV
    df = pd.read_csv(csv_file_path)

    target_col = "Quantity_Sold"
    if target_col not in df.columns:
        raise ValueError(f"CSV must have a '{target_col}' column as target")

    # Convert Date column to numeric features
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"])
        df["Year"] = df["Date"].dt.year
        df["Month"] = df["Date"].dt.month
        df["Day"] = df["Date"].dt.day
        df = df.drop("Date", axis=1)

    # Encode categorical columns
    cat_cols = ["Product_ID", "Product_Name", "Store_ID"]
    encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le

    # Save encoders
    joblib.dump(encoders, MODELS_DIR / f"{model_name}_encoders.pkl")

    # Features & target
    X = df.drop(target_col, axis=1)
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train RandomForest
    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)

    # Evaluate
    pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, pred)
    r2 = r2_score(y_test, pred)

    # Save model
    joblib.dump(model, MODELS_DIR / f"{model_name}.pkl")

    return {"message": "Training completed successfully", "mae": mae, "r2": r2}
