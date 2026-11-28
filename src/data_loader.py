import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import config


def load_data():
    if config.DATASET_SOURCE == "huggingface":
        from datasets import load_dataset
        ds = load_dataset("cardiffnlp/tweet_eval", "sentiment")
        train_df = pd.DataFrame(ds["train"])[["text", "label"]]
        val_df = pd.DataFrame(ds["validation"])[["text", "label"]]
        test_df = pd.DataFrame(ds["test"])[["text", "label"]]
        label_names = ["Negative", "Neutral", "Positive"]
        return train_df, val_df, test_df, label_names

    path = config.LOCAL_FILE_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Veri seti bulunamadı: {path}\n"
            f"Dosyanı 'data/' klasörüne koyup config.py içindeki LOCAL_FILE_PATH ayarını güncelle."
        )

    # Dosya uzantısına göre otomatik okuma
    suffix = path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(path)
    elif suffix in (".xlsx", ".xls"):
        df = pd.read_excel(path)
    elif suffix == ".parquet":
        df = pd.read_parquet(path)
    else:
        raise ValueError(f"Desteklenmeyen dosya formatı: {suffix}")

    # Gerekli sütunları seç, boş kayıtları temizle
    df = df[[config.TEXT_COL, config.LABEL_COL]].dropna().copy()
    df.columns = ["text", "label"]
    df["text"] = df["text"].astype(str)

    # Etiketleri 0, 1, 2... tam sayılarına dönüştür
    le = LabelEncoder()
    df["label"] = le.fit_transform(df["label"])
    label_names = [str(c) for c in le.classes_]

    # Stratified (sınıf dengesini koruyan) 70 / 15 / 15 bölme
    train_df, temp_df = train_test_split(
        df, test_size=0.30, random_state=config.SEED, stratify=df["label"]
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, random_state=config.SEED, stratify=temp_df["label"]
    )

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
        label_names,
    )