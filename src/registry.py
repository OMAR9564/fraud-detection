"""
Basit model registry.

Her eğitilen model, zaman damgalı bir klasöre kaydedilir:
  models/<timestamp>/model.joblib   (scaler + tahminci pipeline'ı)
  models/<timestamp>/meta.json      (metrikler, eşik, veri kaynağı, özellikler)

'current' adlı bir symlink/işaretçi her zaman aktif (production) modeli gösterir.
Bu, ML Engineering'de en küçük ama en kritik parçalardan biridir:
hangi modelin canlıda olduğunu, hangi metriklerle eğitildiğini bilmek.
"""
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import joblib

from . import config

CURRENT_POINTER = config.MODELS_DIR / "current.txt"


def save_model(pipeline, meta: dict) -> Path:
    """Modeli ve metadata'sını yeni bir versiyon klasörüne kaydeder."""
    version = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    version_dir = config.MODELS_DIR / version
    version_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(pipeline, version_dir / "model.joblib")
    meta = {**meta, "version": version, "created_at": datetime.now(timezone.utc).isoformat()}
    (version_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))

    # Yeni modeli aktif yap
    CURRENT_POINTER.write_text(version)
    return version_dir


def _current_version() -> str | None:
    if CURRENT_POINTER.exists():
        v = CURRENT_POINTER.read_text().strip()
        if (config.MODELS_DIR / v).exists():
            return v
    return None


def load_current():
    """Aktif modeli ve metadata'sını yükler. (pipeline, meta) döner."""
    version = _current_version()
    if version is None:
        raise FileNotFoundError(
            "Aktif model yok. Önce eğitin: python -m src.train"
        )
    version_dir = config.MODELS_DIR / version
    pipeline = joblib.load(version_dir / "model.joblib")
    meta = json.loads((version_dir / "meta.json").read_text())
    return pipeline, meta


def list_versions() -> list[dict]:
    """Kayıtlı tüm model versiyonlarını metrikleriyle listeler."""
    out = []
    current = _current_version()
    for d in sorted(config.MODELS_DIR.glob("*/")):
        meta_file = d / "meta.json"
        if meta_file.exists():
            meta = json.loads(meta_file.read_text())
            meta["is_current"] = (d.name == current)
            out.append(meta)
    return out
