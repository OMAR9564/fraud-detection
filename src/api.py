"""
FastAPI servisi: fraud skorlama.

Endpoint'ler:
  GET  /health      -> sağlık kontrolü
  GET  /model-info  -> aktif modelin versiyonu, eşiği, metrikleri
  POST /predict     -> tek işlem -> fraud olasılığı + karar
"""
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import registry
from .monitoring import log_prediction

STATE: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Servis açılışında modeli bir kez yükle (her istekte değil)
    try:
        pipeline, meta = registry.load_current()
        STATE["pipeline"] = pipeline
        STATE["meta"] = meta
        STATE["features"] = meta["features"]
        STATE["threshold"] = meta.get("threshold", 0.5)
    except FileNotFoundError as e:
        STATE["error"] = str(e)
    yield
    STATE.clear()


app = FastAPI(title="Fraud Detection Service", version="1.0.0", lifespan=lifespan)


class Transaction(BaseModel):
    """Özellik adı -> değer sözlüğü. Eğitimdeki özelliklerle aynı olmalı."""
    features: dict[str, float] = Field(
        ...,
        examples=[{"V1": -1.3, "V2": 0.4, "Amount": 149.62}],
    )


class Prediction(BaseModel):
    fraud_probability: float
    is_fraud: bool
    threshold: float
    model_version: str


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "pipeline" in STATE}


@app.get("/model-info")
def model_info():
    if "meta" not in STATE:
        raise HTTPException(503, STATE.get("error", "Model yüklü değil"))
    m = STATE["meta"]
    return {
        "version": m["version"],
        "production_model": m.get("production_model"),
        "threshold": STATE["threshold"],
        "metrics": m.get("metrics"),
        "n_features": len(STATE["features"]),
        "trained_on": m.get("data_source"),
    }


@app.post("/predict", response_model=Prediction)
def predict(tx: Transaction):
    if "pipeline" not in STATE:
        raise HTTPException(503, STATE.get("error", "Model yüklü değil"))

    features = STATE["features"]
    # Eksik özellikleri 0 ile doldur, sırayı/isimleri eğitimdekiyle eşleştir
    row = pd.DataFrame([[tx.features.get(f, 0.0) for f in features]], columns=features)

    proba = float(STATE["pipeline"].predict_proba(row)[0, 1])
    threshold = STATE["threshold"]
    is_fraud = proba >= threshold

    # Drift izleme için tahmini logla (skor dağılımını takip etmek üzere)
    log_prediction(proba=proba, is_fraud=is_fraud,
                   model_version=STATE["meta"]["version"])

    return Prediction(
        fraud_probability=round(proba, 6),
        is_fraud=is_fraud,
        threshold=threshold,
        model_version=STATE["meta"]["version"],
    )
