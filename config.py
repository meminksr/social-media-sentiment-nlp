from pathlib import Path

# Proje dizinleri (çalıştırıldığında otomatik oluşturulur)
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"

for folder in (DATA_DIR, MODELS_DIR, OUTPUTS_DIR):
    folder.mkdir(parents=True, exist_ok=True)

# === VERİ SETİ AYARLARI ===
# Hugging Face'ten cardiffnlp/tweet_eval (sentiment) verisini otomatik çeker
DATASET_SOURCE = "huggingface"
LOCAL_FILE_PATH = DATA_DIR / "dataset.csv"
TEXT_COL = "text"
LABEL_COL = "label"

# Tekrarlanabilirlik
SEED = 42

# TF-IDF Ayarları
TFIDF_MAX_FEATURES = 15000
TFIDF_NGRAM_RANGE = (1, 2)

# Word2Vec & BiLSTM Ayarları
W2V_EMBED_DIM = 100
W2V_WINDOW = 5
W2V_MIN_COUNT = 2
W2V_EPOCHS = 10

MAX_LEN = 45
HIDDEN_DIM = 64
BATCH_SIZE = 64
EPOCHS = 15
LEARNING_RATE = 1e-3
PATIENCE = 3