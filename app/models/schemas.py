from pydantic import BaseModel
from typing import Optional, Dict, Any


class RetentionResponse(BaseModel):
    customer_id: str
    churn_probability: float
    risk_level: str
    status: str
    action: str
    email: Optional[Dict[str, Any]] = None
    latency_sec: Optional[float] = None