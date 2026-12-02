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
DATASET_SOURCE: str = "local"
LOCAL_FILE_PATH: Path = DATA_DIR / "dataset.csv"
TEXT_COL: str = "text"
LABEL_COL: str = "label"

# Tekrarlanabilirlik (Reproducibility)
SEED: int = 42

# === TF-IDF HİPERPARAMETRELERİ ===
TFIDF_MAX_FEATURES: int = 20000
TFIDF_NGRAM_RANGE: tuple[int, int] = (1, 2)

# === SAF WORD2VEC & BiLSTM HİPERPARAMETRELERİ ===
W2V_EMBED_DIM: int = 128
W2V_WINDOW: int = 5
W2V_MIN_COUNT: int = 2
W2V_EPOCHS: int = 15

MAX_LEN: int = 55
HIDDEN_DIM: int = 128
NUM_LAYERS: int = 2
BATCH_SIZE: int = 128
EPOCHS: int = 15
WARMUP_EPOCHS: int = 2
LEARNING_RATE: float = 1.5e-3
FINETUNE_LR: float = 6e-4
PATIENCE: int = 3
