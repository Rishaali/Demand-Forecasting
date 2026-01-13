from datetime import datetime, timedelta
from typing import List
from .schemas import ForecastRequest, ForecastResponse, ForecastPoint
import numpy as np
from sklearn.ensemble import RandomForestRegressor
import pandas as pd

class ForecastManager:

    def run_forecast(self, rag, req: ForecastRequest) -> ForecastResponse:
        df = rag.data.copy()

        history: List[ForecastPoint] = [
            ForecastPoint(date=str(row["date"]), value=float(row["value"]))
            for _, row in df.iterrows()
        ]

        last_date = datetime.strptime(df.iloc[-1]["date"], "%Y-%m-%d")
        future_dates = [
            (last_date + timedelta(days=i+1)).strftime("%Y-%m-%d")
            for i in range(req.steps)
        ]

        if req.model_type == "ml_regressor":
            preds = self.ml_forecast(df, req.steps)
        elif req.model_type == "rag_knn":
            preds = self.rag_knn_forecast(rag, df, req.steps)
        elif req.model_type == "simple_mean":
            preds = [df["value"].mean()] * req.steps
        elif req.model_type == "last_value":
            preds = [df["value"].iloc[-1]] * req.steps
        else:
            preds = [0] * req.steps

        forecast: List[ForecastPoint] = [
            ForecastPoint(date=future_dates[i], value=float(preds[i]))
            for i in range(req.steps)
        ]

        return ForecastResponse(
            file=rag.current_file,
            model_type=req.model_type,
            history=history,
            forecast=forecast
        )

    def rag_knn_forecast(self, rag, df, steps: int) -> List[float]:
        last_val = df["value"].iloc[-1]
        preds: List[float] = []

        for _ in range(steps):
            sims = rag.query_similar(last_val, k=5)
            if sims:
                avg = np.mean([v for _, v in sims])
            else:
                avg = last_val
            preds.append(avg)
            last_val = avg 

        return preds

    def ml_forecast(self, df: pd.DataFrame, steps: int) -> List[float]:
        df = df.reset_index(drop=True)
        df['day'] = np.arange(len(df))
        X = df[['day']].values
        y = df['value'].values

        model = RandomForestRegressor(n_estimators=200, random_state=42)
        model.fit(X, y)

        future_days = np.arange(len(df), len(df) + steps).reshape(-1, 1)
        preds = model.predict(future_days)
        return preds.tolist()
