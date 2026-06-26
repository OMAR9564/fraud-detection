"""Merkezi yapılandırma. Tüm yollar ve sabitler tek yerde."""
from pathlib import Path

# --- Yollar ---
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
DATA_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

# Kaggle "Credit Card Fraud Detection" (ULB) veri seti buraya konur.
# İndirilmezse pipeline otomatik olarak sentetik veri üretir.
RAW_DATA_PATH = DATA_DIR / "creditcard.csv"

# --- Veri ---
TARGET_COL = "Class"          # 1 = fraud, 0 = normal
RANDOM_STATE = 42
TEST_SIZE = 0.2

# --- Eğitim ---
# Karar eşiği: dengesiz veride 0.5 neredeyse hiçbir zaman doğru eşik değildir.
# evaluate.py içindeki tune_threshold ile veriden seçilir, buraya yazılır.
DEFAULT_THRESHOLD = 0.5

# --- Drift izleme ---
DRIFT_LOG_PATH = MODELS_DIR / "prediction_log.jsonl"
