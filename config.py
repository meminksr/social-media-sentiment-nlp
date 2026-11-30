"""
Konfigürasyon ve Hiperparametre Ayarları.

Tüm dosya yolları, model hiperparametreleri ve rastgelelik tohumu (seed)
bu modül üzerinden merkezi olarak yönetilir.
"""

from pathlib import Path

# === DİZİN YAPILANDIRMASI ===
BASE_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = BASE_DIR / "data"
MODELS_DIR: Path = BASE_DIR / "models"
OUTPUTS_DIR: Path = BASE_DIR / "outputs"

# Gerekli çıktı dizinlerini otomatik oluştur
for folder in (DATA_DIR, MODELS_DIR, OUTPUTS_DIR):
    folder.mkdir(parents=True, exist_ok=True)

# === VERİ SETİ AYARLARI ===
DATASET_SOURCE: str = "huggingface"
LOCAL_FILE_PATH: Path = DATA_DIR / "dataset.csv"
TEXT_COL: str = "text"
LABEL_COL: str = "label"

# Tekrarlanabilirlik (Reproducibility)
SEED: int = 42

# === TF-IDF HİPERPARAMETRELERİ ===
TFIDF_MAX_FEATURES: int = 15000
TFIDF_NGRAM_RANGE: tuple[int, int] = (1, 2)

# === WORD2VEC & BiLSTM HİPERPARAMETRELERİ ===
W2V_EMBED_DIM: int = 100
W2V_WINDOW: int = 5
W2V_MIN_COUNT: int = 2
W2V_EPOCHS: int = 10

MAX_LEN: int = 45
HIDDEN_DIM: int = 64
BATCH_SIZE: int = 64
EPOCHS: int = 15
LEARNING_RATE: float = 1e-3
PATIENCE: int = 3
