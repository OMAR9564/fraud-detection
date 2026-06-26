"""
Basit production izleme.

Her /predict çağrısının skorunu JSONL olarak loglar. Sonra
check_drift() ile canlı skor dağılımını eğitimdeki beklenen
dağılımla karşılaştırırsın. Skor dağılımı kayıyorsa (drift),
modelin yeniden eğitilmesi gerekebilir.

Not: Burada hafif, bağımlılıksız bir yaklaşım var. Üretimde
Evidently / Prometheus gibi araçlara bağlanır.
"""
import json
from datetime import datetime, timezone

import numpy as np

from . import config


def log_prediction(proba: float, is_fraud: bool, model_version: str) -> None:
    record = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "proba": round(float(proba), 6),
        "is_fraud": bool(is_fraud),
        "model_version": model_version,
    }
    with open(config.DRIFT_LOG_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")


def check_drift(expected_fraud_rate: float, window: int = 1000) -> dict:
    """Son N tahminde 'fraud' işaretlenme oranını beklenenle karşılaştırır."""
    if not config.DRIFT_LOG_PATH.exists():
        return {"status": "no_data"}

    with open(config.DRIFT_LOG_PATH) as f:
        rows = [json.loads(line) for line in f][-window:]

    if not rows:
        return {"status": "no_data"}

    observed_rate = float(np.mean([r["is_fraud"] for r in rows]))
    # Basit kural: gözlenen oran beklenenin 3 katını aşarsa uyar
    drift = observed_rate > max(expected_fraud_rate * 3, 0.01)
    return {
        "status": "drift" if drift else "ok",
        "n_predictions": len(rows),
        "observed_fraud_rate": round(observed_rate, 4),
        "expected_fraud_rate": round(expected_fraud_rate, 4),
    }
