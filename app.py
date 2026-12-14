"""Part F - Swiggy Care Copilot API (localhost only).

Start from the repository root:
    uvicorn app:app --host 127.0.0.1 --port 8000
Endpoints: GET /health, POST /predict-risk, POST /triage, POST /ask
"""
from __future__ import annotations

import re
from datetime import datetime
from typing import Literal, Optional

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.agent import run_agent
from src.memory import Memory
from src.predict import RISK_THRESHOLD, load_model, predict_one
from src.text import ROUTING_CLASSIFIER, classify_ticket

MODEL_VERSION = "v2"
app = FastAPI(title="Swiggy Care Copilot", version="1.0.0",
              description="Refund-risk scoring, ticket triage and a policy-grounded care agent (synthetic data).")
SESSIONS: dict[str, Memory] = {}          # one Memory per session_id


class OrderIn(BaseModel):
    """The cleaned-order fields predict_one needs (everything except refund_requested)."""
    model_config = ConfigDict(extra="forbid")
    order_id: str = Field(pattern=r"^ORD\d{6}$")
    customer_id: str = Field(pattern=r"^C\d{4}$")
    order_date: str = Field(description="YYYY-MM-DD or DD-MM-YYYY")
    order_hour: int = Field(ge=0, le=23)
    city: str = Field(min_length=1)
    city_tier: Literal["Metro", "Tier-2"]
    cuisine_category: Literal["North Indian", "South Indian", "Biryani", "Fast Food", "Desserts", "Chinese"]
    membership_level: Literal["Basic", "Silver", "Gold"]
    payment_mode: Literal["UPI", "Card", "Cash on Delivery", "Wallet"]
    weather: Literal["Clear", "Rain"]
    items_count: int = Field(ge=1, le=50)
    order_value_inr: float = Field(gt=0)
    delivery_distance_km: float = Field(gt=0)
    promised_eta_min: int = Field(gt=0)
    actual_delivery_min: int = Field(gt=0)
    restaurant_rating: Optional[float] = Field(default=None, ge=1, le=5)
    customer_age: Optional[float] = Field(default=None, ge=10, le=110)
    customer_tenure_days: int = Field(ge=0)
    orders_last_90d: int = Field(ge=0)
    avg_order_value_inr: float = Field(gt=0)
    is_high_value_order: Optional[bool] = None

    @field_validator("order_date")
    @classmethod
    def _date(cls, v: str) -> str:
        for fmt in ("%Y-%m-%d", "%d-%m-%Y"):
            try:
                datetime.strptime(v, fmt)
                return v
            except ValueError:
                pass
        raise ValueError("order_date must be YYYY-MM-DD or DD-MM-YYYY")


class RiskOut(BaseModel):
    order_id: str
    risk_probability: float
    risk_threshold: float
    is_risky: bool
    model_version: str


class TriageIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=2000)

    @field_validator("text")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("text must contain at least one non-space character")
        return v


class TriageOut(BaseModel):
    category: str
    confidence: float
    classifier: str


class AskIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str = Field(max_length=2000)
    session_id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_\-]+$")


class AskOut(BaseModel):
    session_id: str
    answer: str
    tools_called: list[str]
    trace: list[dict]


@app.exception_handler(Exception)
async def _unhandled(request: Request, exc: Exception):           # never crash: return an error response
    return JSONResponse(status_code=500, content={"error": type(exc).__name__, "detail": str(exc)})


@app.get("/health")
def health() -> dict:
    model = load_model(MODEL_VERSION)
    return {"status": "ok", "model_version": MODEL_VERSION, "model_type": type(model.named_steps["clf"]).__name__,
            "risk_threshold": RISK_THRESHOLD, "ticket_classifier": ROUTING_CLASSIFIER, "active_sessions": len(SESSIONS)}


@app.post("/predict-risk", response_model=RiskOut)
def predict_risk(order: OrderIn) -> RiskOut:
    data = order.model_dump()
    if data["is_high_value_order"] is None:
        data.pop("is_high_value_order")
    p = predict_one(data, version=MODEL_VERSION)
    return RiskOut(order_id=order.order_id, risk_probability=round(p, 6), risk_threshold=RISK_THRESHOLD,
                   is_risky=p >= RISK_THRESHOLD, model_version=MODEL_VERSION)


@app.post("/triage", response_model=TriageOut)
def triage(body: TriageIn) -> TriageOut:
    cat, conf = classify_ticket(body.text)
    return TriageOut(category=cat, confidence=round(conf, 6), classifier=ROUTING_CLASSIFIER)


@app.post("/ask", response_model=AskOut)
def ask(body: AskIn) -> AskOut:
    mem = SESSIONS.setdefault(body.session_id, Memory())
    result = run_agent(body.message, mem)
    return AskOut(session_id=body.session_id, answer=result["answer"], tools_called=result["tools_called"],
                  trace=jsonable_encoder(result["trace"], custom_encoder={float: lambda x: round(x, 6)}))
