"""
Veri Yükleme ve Stratifiye Bölümleme Modülü.

Sosyal medya duygu analizi veri kümesini yerel CSV dosyalarından yükleyerek
sınıf dengesini koruyan (Stratified 80 / 10 / 10) eğitim, doğrulama ve test
kümelerini oluşturur.
"""

from typing import Tuple, List
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import config

DEFAULT_LABELS: List[str] = ["Negative", "Neutral", "Positive"]


def _stratified_split(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Tekrarlı tweetleri ve satır içi boşlukları temizler, 80/10/10 stratifiye bölme uygular."""
    clean_df = df[["text", "label"]].dropna().copy()
    clean_df["text"] = clean_df["text"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    clean_df["_norm"] = clean_df["text"].str.lower()
    clean_df = clean_df.drop_duplicates(subset=["_norm"]).drop(columns=["_norm"]).reset_index(drop=True)

    train_df, temp_df = train_test_split(
        clean_df, test_size=0.20, random_state=config.SEED, stratify=clean_df["label"]
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, random_state=config.SEED, stratify=temp_df["label"]
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def load_data() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, List[str]]:
    """
    Veri kümesini yükler ve train/val/test kümeleri ile sınıf isimlerini döndürür.

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, List[str]]:
            train_df, val_df, test_df ve label_names listesi.
    """
    train_csv = config.DATA_DIR / "train.csv"
    val_csv = config.DATA_DIR / "val.csv"
    test_csv = config.DATA_DIR / "test.csv"

    # 1. Hazırlanmış stratifiye eğitim, doğrulama ve test dosyaları mevcutsa doğrudan oku
    if train_csv.exists() and val_csv.exists() and test_csv.exists():
        train_df = pd.read_csv(train_csv)[["text", "label"]]
        val_df = pd.read_csv(val_csv)[["text", "label"]]
        test_df = pd.read_csv(test_csv)[["text", "label"]]
        return train_df, val_df, test_df, DEFAULT_LABELS

    # 2. Tekil yerel veri dosyasından stratifiye bölme oluştur
    path = config.LOCAL_FILE_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Veri seti bulunamadı: {path}\n"
            f"Lütfen 'data/' klasöründe train.csv, val.csv, test.csv veya {path.name} bulunduğundan emin olun."
        )

    suffix = path.suffix.lower()
    if suffix == ".csv":
        raw_df = pd.read_csv(path)
    elif suffix in (".xlsx", ".xls"):
        raw_df = pd.read_excel(path)
    elif suffix == ".parquet":
        raw_df = pd.read_parquet(path)
    else:
        raise ValueError(f"Desteklenmeyen dosya formatı: {suffix}")

    raw_df = raw_df[[config.TEXT_COL, config.LABEL_COL]].dropna().copy()
    raw_df.columns = ["text", "label"]

    encoder = LabelEncoder()
    raw_df["label"] = encoder.fit_transform(raw_df["label"])
    label_names = [str(cls) for cls in encoder.classes_]

    train_df, val_df, test_df = _stratified_split(raw_df)
    return train_df, val_df, test_df, label_names
