from pydantic import BaseModel

class ChurnRequest(BaseModel):
    plan: str
    country: str
    org_size: str
    monthly_price: float
    total_events: int
    events_last_7d: int
    events_last_30d: int
    events_last_90d: int
    days_since_last_event: int
    avg_session_length: float
    payment_failures_90d: int
    days_since_last_payment: int

class ChurnResponse(BaseModel):
    churn_probability: float
