import json
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel, Field


import logging

from app.rag import answer, REFUSAL_TEXT
from guardrails.input_guard import check_input
from guardrails.output_guard import check_output


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"

MODEL_VERSION = "1.0.0"


# Request validation
class OrderRequest(BaseModel):
    restaurant_id: int = Field(ge=1)
    order_ts: datetime
    city: str = Field(min_length=1)
    items: int = Field(ge=1)   
    order_value_inr: float = Field(ge=0)
    distance_km: float = Field(ge=0)
    prep_time_min: float = Field(ge=0)
    rider_load: float = Field(ge=0)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: str = Field(min_length=1)
    promo_used: Literal[0, 1]


class SupportRequest(BaseModel):
    question: str = Field(
        min_length=1,
        max_length=2000,
    )


# Load saved models once at startup
@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.eta_pipeline = joblib.load(
        MODEL_DIR / "eta_pipeline.joblib"
    )

    app.state.cancel_pipeline = joblib.load(
        MODEL_DIR / "cancel_pipeline.joblib"
    )

    config = json.loads(
        (MODEL_DIR / "cancel_threshold.json")
        .read_text(encoding="utf-8-sig")
    )

    app.state.cancel_threshold = float(
        config["threshold"]
    )

    print("ETA pipeline loaded successfully.")
    print("Cancellation pipeline loaded successfully.")
    print(
        "Cancellation threshold:",
        app.state.cancel_threshold,
    )

    yield


app = FastAPI(
    title="Order Intelligence API",
    description=(
        "Delivery ETA, cancellation risk "
        "and customer support service."
    ),
    version=MODEL_VERSION,
    lifespan=lifespan,
)



def request_to_dataframe(request):
    return pd.DataFrame([
        request.model_dump(mode="json")
    ])


@app.get("/")
def welcome():
    return {
        "message": "Welcome to the Order Intelligence API"
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info():
    eta = app.state.eta_pipeline
    cancel = app.state.cancel_pipeline

    return {
        "eta_model": {
            "name": type(
                eta.named_steps["model"]
            ).__name__,
            "version": MODEL_VERSION,
            "features": (
                eta.named_steps["preprocessing"]
                .get_feature_names_out()
                .tolist()
            ),
        },
        "cancel_model": {
             "name": type(
                cancel.named_steps["model"]
            ).__name__,
            "version": MODEL_VERSION,
            "features": (
                cancel.named_steps["preprocessing"]
                .get_feature_names_out()
                .tolist()
            ),
            "threshold": app.state.cancel_threshold,
        },
        "request_features": list(
            OrderRequest.model_fields
        ),
    }


@app.post("/predict/eta")
def predict_eta(request: OrderRequest):
    df = request_to_dataframe(request)

    prediction = float(
        app.state.eta_pipeline.predict(df)[0]
    )

    return {
        "eta_minutes": prediction,
        "model_version": MODEL_VERSION,
    }


@app.post("/predict/cancel-risk")
def predict_cancel_risk(request: OrderRequest):
    df = request_to_dataframe(request)

    probability = float(
        app.state.cancel_pipeline.predict_proba(df)[0, 1]
    )

    threshold = app.state.cancel_threshold

    return {
        "cancel_probability": probability,
        "flag": bool(probability >= threshold),
        "threshold": threshold,
        "model_version": MODEL_VERSION,
    }


@app.post("/support/ask")
def support_ask(request: SupportRequest):
    question = request.question

    input_decision = check_input(question)

    if input_decision["blocked"]:
        return {
            "answer": REFUSAL_TEXT,
            "refused": True,
            "sources": [],
            "guardrails": {
                "input": input_decision,
                "threshold_passed": None,
                "output": None,
            },
        }

    try:
        result = answer(question)

    except Exception:
        logging.getLogger(__name__).exception(
            "Support retrieval failed"
        )

        return {
            "answer": REFUSAL_TEXT,
            "refused": True,
            "sources": [],
            "guardrails": {
                "input": input_decision,
                "threshold_passed": None,
                "output": None,
                "retrieval_error": True,
            },
        }

    output_decision = check_output(
        result["answer"]
    )

    return {
        "answer": output_decision["answer"],
        "refused": result["refused"],
        "sources": result["sources"],
        "similarity": result["similarity"],
        "threshold": result["threshold"],
        "guardrails": {
            "input": input_decision,
            "threshold_passed": result["threshold_passed"],
            "output":{
                key: value
                for key , value in output_decision.items()
                if key != "answer"
            },
        },
    }