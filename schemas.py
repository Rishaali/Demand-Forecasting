from pydantic import BaseModel
from typing import List, Optional


class ForecastRequest(BaseModel):
    product_id: int                       
    quantity: int = 1                     
    date: str                             
    model_type: Optional[str] = "ml_regressor"  
    steps: int                            


class ForecastPoint(BaseModel):
    date: str
    value: float                          


class ForecastResponse(BaseModel):
    file: str                             
    model_type: str                        
    history: List[ForecastPoint]           
    forecast: List[ForecastPoint]          


class QARequest(BaseModel):
    question: str
