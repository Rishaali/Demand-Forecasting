from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
import shutil
import joblib
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
import numpy as np

app = FastAPI()

# ===== CORS =====
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ===== Directories =====
UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)
MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)

# ===== Helper: train model =====
def process_and_train(file_path: str, product_name: str):
    df = pd.read_csv(file_path)

    # Required columns
    required_cols = ["Date", "Product_ID", "Product_Name", "Store_ID", "Quantity_Sold", "Price"]
    if not all(col in df.columns for col in required_cols):
        raise ValueError(f"CSV must have columns: {', '.join(required_cols)}")

    df = df.sort_values("Date").reset_index(drop=True)
    df["Date"] = pd.to_datetime(df["Date"])
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["Day"] = df["Date"].dt.day

    # Filter product case-insensitively
    product_mask = df["Product_Name"].str.lower() == product_name.lower()
    df = df[product_mask]
    if df.empty:
        raise ValueError(f"No data found for product: {product_name}")

    # Encode categorical columns
    encoders = {}
    for col in ["Product_ID", "Product_Name", "Store_ID"]:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le

    X = df[["Product_ID", "Product_Name", "Store_ID", "Price", "Year", "Month", "Day"]]
    y = df["Quantity_Sold"]

    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(X, y)

    # Save model and encoders
    model_path = MODELS_DIR / f"{product_name.lower()}.pkl"
    enc_path = MODELS_DIR / f"{product_name.lower()}_encoders.pkl"
    joblib.dump(model, model_path)
    joblib.dump(encoders, enc_path)

    # Compute metrics
    y_pred = model.predict(X)
    mae = np.mean(np.abs(y - y_pred))
    r2 = model.score(X, y)

    return {"message": "Training successful", "mae": round(mae, 2), "r2": round(r2, 2)}

# ===== Upload CSV & Train =====
@app.post("/upload-csv")
async def upload_csv(file: UploadFile = File(...), product_name: str = Form(...)):
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are allowed")

    file_path = UPLOAD_DIR / file.filename
    with open(file_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        result = process_and_train(str(file_path), product_name)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return {
        "success": True,
        "message": result["message"],
        "mae": result["mae"],
        "r2": result["r2"]
    }

# ===== Forecast endpoint =====
@app.post("/forecast")
async def forecast(product_name: str = Form(...), steps: int = Form(...)):
    model_path = MODELS_DIR / f"{product_name.lower()}.pkl"
    enc_path = MODELS_DIR / f"{product_name.lower()}_encoders.pkl"
    csv_files = list(UPLOAD_DIR.glob("*.csv"))

    if not model_path.exists() or not enc_path.exists() or not csv_files:
        raise HTTPException(status_code=404, detail="Trained model or CSV not found. Upload CSV first.")

    # Load model and encoders
    model = joblib.load(model_path)
    encoders = joblib.load(enc_path)

    # Find CSV containing the product (case-insensitive)
    df = pd.concat([pd.read_csv(f) for f in csv_files], ignore_index=True)
    df["Product_Name_lower"] = df["Product_Name"].str.lower()
    df = df[df["Product_Name_lower"] == product_name.lower()]
    if df.empty:
        raise HTTPException(status_code=404, detail=f"No data found for product: {product_name}")

    df = df.sort_values("Date").reset_index(drop=True)
    df["Date"] = pd.to_datetime(df["Date"])

    last_row = df.iloc[-1].copy()
    last_row["Year"] = last_row["Date"].year
    last_row["Month"] = last_row["Date"].month
    last_row["Day"] = last_row["Date"].day

    forecast_list = []

    for i in range(1, steps + 1):
        next_date = last_row["Date"] + pd.Timedelta(days=i)
        last_row["Year"] = next_date.year
        last_row["Month"] = next_date.month
        last_row["Day"] = next_date.day

        # Encode categorical safely
        for col in ["Product_ID", "Product_Name", "Store_ID"]:
            val = last_row[col]
            if val in encoders[col].classes_:
                last_row[col] = encoders[col].transform([val])[0]
            else:
                last_row[col] = 0  # unseen label mapped to 0

        X_pred = last_row[["Product_ID", "Product_Name", "Store_ID", "Price", "Year", "Month", "Day"]].to_frame().T
        pred = model.predict(X_pred)[0]

        forecast_list.append({
            "Date": next_date.strftime("%Y-%m-%d"),
            "Product": df.iloc[-1]["Product_Name"],
            "Predicted Quantity": round(pred, 2)
        })

    return {"forecast": forecast_list}

# ===== Forecast History =====
@app.get("/forecast-history")
async def forecast_history(product_name: str):
    csv_files = list(UPLOAD_DIR.glob("*.csv"))
    df = pd.concat([pd.read_csv(f) for f in csv_files], ignore_index=True)
    df["Product_Name_lower"] = df["Product_Name"].str.lower()
    df = df[df["Product_Name_lower"] == product_name.lower()]
    if df.empty:
        raise HTTPException(status_code=404, detail=f"No data found for product: {product_name}")

    df["Date"] = pd.to_datetime(df["Date"])
    history = df[["Date", "Quantity_Sold"]].sort_values("Date").to_dict(orient="records")
    for row in history:
        row["Date"] = row["Date"].strftime("%Y-%m-%d")

    return {"history": history}

# ===== Health check =====
@app.get("/")
async def root():
    return {"message": "Backend is running"}
