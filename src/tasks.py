"""
Celery ile zamanlanmış yeniden eğitim (retraining).

ML Engineering hikâyesinin tamamlayıcısı: modeli bir kez eğitip
unutmazsın; periyodik olarak (veya drift tespit edilince) yeniden
eğitir ve registry'ye yeni versiyon olarak yazarsın.

Çalıştırma:
  celery -A src.tasks worker --loglevel=info
  celery -A src.tasks beat --loglevel=info   (zamanlama için)
"""
import os

from celery import Celery
from celery.schedules import crontab

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")

celery_app = Celery("fraud", broker=REDIS_URL, backend=REDIS_URL)
celery_app.conf.beat_schedule = {
    "retrain-daily": {
        "task": "src.tasks.retrain_model",
        "schedule": crontab(hour=3, minute=0),  # her gece 03:00
    },
}


@celery_app.task
def retrain_model() -> dict:
    """Pipeline'ı yeniden çalıştırır, yeni model versiyonu üretir."""
    from . import train
    train.main(skip_nn=True)  # zamanlanmış işte NN'i atla, hızlı tut
    return {"status": "retrained"}


@celery_app.task
def drift_report() -> dict:
    """Aktif modelin beklenen fraud oranına göre drift raporu üretir."""
    from . import monitoring, registry
    _, meta = registry.load_current()
    return monitoring.check_drift(expected_fraud_rate=meta.get("fraud_rate", 0.0035))
