from pydantic import BaseModel
from typing import Dict, Any, Optional

class PredictionResponse(BaseModel):
    probability: float
    classification: str
    heatmap_base64: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None
    
class ErrorResponse(BaseModel):
    detail: str
