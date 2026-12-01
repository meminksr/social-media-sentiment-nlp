"""
Veri Yükleme ve Stratifiye Bölümleme Modülü.

TweetEval veri setini yerel CSV dosyalarından veya Hugging Face Hub üzerinden
yükleyerek sınıf dengesini koruyan (Stratified 80 / 10 / 10) eğitim, doğrulama
ve test kümelerini oluşturur.
"""

from typing import Tuple, List
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import config


def _stratified_split(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Tekrarlı tweetleri ayıklar ve sınıf oranlarını koruyan 80/10/10 bölme uygular."""
    df = df[["text", "label"]].dropna().copy()
    df["text"] = df["text"].astype(str)
    df["_norm"] = df["text"].str.lower().str.strip()
    df = df.drop_duplicates(subset=["_norm"]).drop(columns=["_norm"]).reset_index(drop=True)

    train_df, temp_df = train_test_split(
        df, test_size=0.20, random_state=config.SEED, stratify=df["label"]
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

    # 1. Yerel olarak önceden hazırlanmış stratifiye split'ler varsa doğrudan oku
    if train_csv.exists() and val_csv.exists() and test_csv.exists():
        train_df = pd.read_csv(train_csv)[["text", "label"]]
        val_df = pd.read_csv(val_csv)[["text", "label"]]
        test_df = pd.read_csv(test_csv)[["text", "label"]]
        label_names = ["Negative", "Neutral", "Positive"]
        return train_df, val_df, test_df, label_names

    # 2. Hugging Face üzerinden indir, stratifiye 80/10/10 böl ve önbelleğe kaydet
    if config.DATASET_SOURCE == "huggingface":
        from datasets import load_dataset
        ds = load_dataset("cardiffnlp/tweet_eval", "sentiment")
        full_df = pd.concat(
            [pd.DataFrame(ds["train"]), pd.DataFrame(ds["validation"]), pd.DataFrame(ds["test"])],
            ignore_index=True,
        )
        train_df, val_df, test_df = _stratified_split(full_df)
        train_df.to_csv(train_csv, index=False)
        val_df.to_csv(val_csv, index=False)
        test_df.to_csv(test_csv, index=False)
        label_names = ["Negative", "Neutral", "Positive"]
        return train_df, val_df, test_df, label_names

    # 3. Yerel genel dosya yolu kontrolü
    path = config.LOCAL_FILE_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Veri seti bulunamadı: {path}\n"
            f"Dosyanızı 'data/' klasörüne koyup config.py içindeki LOCAL_FILE_PATH ayarını güncelleyin."
        )

    suffix = path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(path)
    elif suffix in (".xlsx", ".xls"):
        df = pd.read_excel(path)
    elif suffix == ".parquet":
        df = pd.read_parquet(path)
    else:
        raise ValueError(f"Desteklenmeyen dosya formatı: {suffix}")

    df = df[[config.TEXT_COL, config.LABEL_COL]].dropna().copy()
    df.columns = ["text", "label"]
    le = LabelEncoder()
    df["label"] = le.fit_transform(df["label"])
    label_names = [str(c) for c in le.classes_]

    train_df, val_df, test_df = _stratified_split(df)
    return train_df, val_df, test_df, label_names
