"""
Veri yükleme.

Gerçek Kaggle veri seti (data/creditcard.csv) varsa onu kullanır.
Yoksa, aynı yapıda (V1..V28 + Amount + Class) gerçekçi bir sentetik
veri üretir; böylece repoyu klonlayan herkes indirme yapmadan
pipeline'ı uçtan uca çalıştırabilir.
"""
import numpy as np
import pandas as pd

from . import config


def _make_synthetic(n_samples: int = 60_000, fraud_rate: float = 0.0035) -> pd.DataFrame:
    """Kaggle creditcard.csv yapısını taklit eden dengesiz veri üretir.

    Fraud sınıfı, normal sınıftan kasıtlı olarak biraz kaydırılmış
    bir dağılımdan örneklenir; böylece model öğrenecek gerçek bir
    sinyal bulur ama problem yine de zordur (örtüşen dağılımlar).
    """
    rng = np.random.default_rng(config.RANDOM_STATE)
    n_fraud = int(n_samples * fraud_rate)
    n_normal = n_samples - n_fraud
    n_features = 28  # V1..V28

    normal = rng.normal(loc=0.0, scale=1.0, size=(n_normal, n_features))
    # Fraud sınıfının ortalamasını birkaç özellikte kaydır + varyansı artır
    shift = np.zeros(n_features)
    shift[[0, 2, 3, 9, 13, 16]] = [-2.2, 1.8, -1.5, 2.0, -1.7, 1.4]
    fraud = rng.normal(loc=shift, scale=1.6, size=(n_fraud, n_features))

    X = np.vstack([normal, fraud])
    y = np.concatenate([np.zeros(n_normal), np.ones(n_fraud)]).astype(int)

    # Amount: fraud işlemleri ortalamada biraz daha küçük/değişken
    amount_normal = rng.gamma(shape=2.0, scale=40.0, size=n_normal)
    amount_fraud = rng.gamma(shape=1.2, scale=70.0, size=n_fraud)
    amount = np.concatenate([amount_normal, amount_fraud])

    cols = {f"V{i+1}": X[:, i] for i in range(n_features)}
    cols["Amount"] = amount
    cols[config.TARGET_COL] = y
    df = pd.DataFrame(cols)

    # Satırları karıştır
    return df.sample(frac=1.0, random_state=config.RANDOM_STATE).reset_index(drop=True)


def load_data() -> tuple[pd.DataFrame, str]:
    """Veriyi yükler. (DataFrame, kaynak_etiketi) döner."""
    if config.RAW_DATA_PATH.exists():
        df = pd.read_csv(config.RAW_DATA_PATH)
        # 'Time' sütunu modelleme için faydasız, varsa düş
        if "Time" in df.columns:
            df = df.drop(columns=["Time"])
        return df, "kaggle"
    return _make_synthetic(), "synthetic"


if __name__ == "__main__":
    df, source = load_data()
    fraud_rate = df[config.TARGET_COL].mean()
    print(f"Kaynak: {source}")
    print(f"Satır: {len(df):,} | Özellik: {df.shape[1] - 1}")
    print(f"Fraud oranı: {fraud_rate:.4%}  ({int(df[config.TARGET_COL].sum())} adet)")
