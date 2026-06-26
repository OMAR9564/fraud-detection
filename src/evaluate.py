"""
Dengesiz (skewed) veri için doğru metrikler.

Kurs notu: Fraud verisinde accuracy yanıltıcıdır (%99.7 her şeye 'normal'
diyerek bile elde edilir). Bu yüzden precision / recall / F1 ve
precision-recall trade-off kullanılır. Eşik (threshold) 0.5 değil,
veriden seçilir.
"""
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def full_metrics(y_true, y_proba, threshold: float) -> dict:
    """Verilen eşikte tüm önemli metrikleri hesaplar."""
    y_pred = (y_proba >= threshold).astype(int)
    return {
        "threshold": round(float(threshold), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        # Eşikten bağımsız, sıralama kalitesi metrikleri:
        "roc_auc": round(float(roc_auc_score(y_true, y_proba)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_proba)), 4),
    }


def tune_threshold(y_true, y_proba) -> float:
    """F1'i maksimize eden karar eşiğini precision-recall eğrisinden seçer.

    Gerçekte bu seçim iş hedefine göre yapılır (ör. recall'ı sabit tut,
    false positive'i minimize et). Burada dengeli bir başlangıç için F1.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    # son eleman için threshold yok; hizala
    f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    best_idx = int(np.argmax(f1))
    return float(thresholds[best_idx])
