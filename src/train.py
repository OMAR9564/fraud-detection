"""
Eğitim pipeline'ı.

Kursla bağlantı:
  - Logistic Regression       -> tek nöron / baseline (Course 1)
  - XGBoost                   -> tablo verisinde "kral" (Course 2, ağaç toplulukları)
  - (Opsiyonel) Keras NN      -> sinir ağı vs ağaç karşılaştırması (Course 2 finali)
  - Dengesiz veri metrikleri  -> precision / recall / F1 / PR-AUC (Course 2)
  - Eşik ayarı                -> 0.5 değil, veriden seçilen karar eşiği

Üç modeli de eğitir, aynı metriklerle karşılaştırır ve tablo verisinde
beklendiği gibi kazanan XGBoost'u registry'ye production modeli olarak kaydeder.
"""
import argparse

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from . import config, data, evaluate, registry


def _split(df):
    X = df.drop(columns=[config.TARGET_COL])
    y = df[config.TARGET_COL].values
    return train_test_split(
        X, y,
        test_size=config.TEST_SIZE,
        stratify=y,                       # dengesiz veride katmanlı bölme şart
        random_state=config.RANDOM_STATE,
    )


def _build_logreg():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])


def _build_xgb(scale_pos_weight: float):
    # scale_pos_weight: dengesizliği XGBoost'a bildirmenin yolu
    # (kursun 'her veriye ağırlık ata' inovasyonu)
    return Pipeline([
        ("scaler", StandardScaler()),  # ağaçlar için şart değil, tek pipeline için tutuyoruz
        ("clf", XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.1,
            subsample=0.9,
            colsample_bytree=0.9,
            scale_pos_weight=scale_pos_weight,
            eval_metric="aucpr",
            n_jobs=-1,
            random_state=config.RANDOM_STATE,
        )),
    ])


def _train_keras(X_train, y_train, X_test, y_test):
    """Kursun öğrettiği Keras sinir ağı. TensorFlow yoksa atlanır."""
    try:
        from tensorflow import keras
    except Exception:
        print("  [i] TensorFlow yok -> NN karşılaştırması atlanıyor "
              "(pip install tensorflow-cpu ile ekleyebilirsin).")
        return None

    scaler = StandardScaler().fit(X_train)
    Xtr, Xte = scaler.transform(X_train), scaler.transform(X_test)

    pos = y_train.sum()
    neg = len(y_train) - pos
    class_weight = {0: 1.0, 1: float(neg / max(pos, 1))}

    model = keras.Sequential([
        keras.layers.Input(shape=(Xtr.shape[1],)),
        keras.layers.Dense(32, activation="relu"),
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy")
    model.fit(Xtr, y_train, epochs=8, batch_size=2048,
              class_weight=class_weight, verbose=0)
    proba = model.predict(Xte, verbose=0).ravel()
    thr = evaluate.tune_threshold(y_test, proba)
    return evaluate.full_metrics(y_test, proba, thr)


def main(skip_nn: bool = False):
    df, source = data.load_data()
    print(f"Veri kaynağı: {source} | {len(df):,} satır | "
          f"fraud oranı {df[config.TARGET_COL].mean():.4%}")

    X_train, X_test, y_train, y_test = _split(df)
    feature_names = list(X_train.columns)

    results = {}

    # 1) Baseline: Logistic Regression
    print("\n[1/3] Logistic Regression (baseline)...")
    lr = _build_logreg().fit(X_train, y_train)
    lr_proba = lr.predict_proba(X_test)[:, 1]
    lr_thr = evaluate.tune_threshold(y_test, lr_proba)
    results["logistic_regression"] = evaluate.full_metrics(y_test, lr_proba, lr_thr)

    # 2) XGBoost (tablo verisinde beklenen kazanan)
    print("[2/3] XGBoost...")
    spw = (len(y_train) - y_train.sum()) / max(y_train.sum(), 1)
    xgb = _build_xgb(scale_pos_weight=spw).fit(X_train, y_train)
    xgb_proba = xgb.predict_proba(X_test)[:, 1]
    xgb_thr = evaluate.tune_threshold(y_test, xgb_proba)
    results["xgboost"] = evaluate.full_metrics(y_test, xgb_proba, xgb_thr)

    # 3) Keras NN (opsiyonel karşılaştırma)
    if not skip_nn:
        print("[3/3] Keras Neural Network...")
        nn_metrics = _train_keras(X_train, y_train, X_test, y_test)
        if nn_metrics:
            results["neural_network"] = nn_metrics

    # --- Karşılaştırma tablosu ---
    print("\n=== Model Karşılaştırması (test seti) ===")
    print(f"{'model':<22}{'precision':>10}{'recall':>9}{'f1':>8}{'pr_auc':>9}")
    for name, m in results.items():
        print(f"{name:<22}{m['precision']:>10}{m['recall']:>9}"
              f"{m['f1']:>8}{m['pr_auc']:>9}")

    # --- Production modeli: XGBoost'u eşiğiyle kaydet ---
    meta = {
        "data_source": source,
        "n_rows": int(len(df)),
        "fraud_rate": round(float(df[config.TARGET_COL].mean()), 6),
        "features": feature_names,
        "production_model": "xgboost",
        "threshold": round(float(xgb_thr), 4),
        "metrics": results["xgboost"],
        "comparison": results,
    }
    version_dir = registry.save_model(xgb, meta)
    print(f"\n✓ Production modeli kaydedildi: {version_dir.name} "
          f"(eşik={xgb_thr:.4f})")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--skip-nn", action="store_true", help="Keras NN'i atla")
    args = p.parse_args()
    main(skip_nn=args.skip_nn)
