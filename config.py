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
PRETRAINED_NPZ_PATH: Path = MODELS_DIR / "pretrained_mikolov_300d.npz"
TEXT_COL: str = "text"
LABEL_COL: str = "label"

# Tekrarlanabilirlik (Reproducibility)
SEED: int = 42

# Stratifiye 80/10/10 bölmede sınıf dağılımları korunduğu için ağırlıksız (0.0)
# Cross-Entropy en yüksek genel doğruluğu (Accuracy) sağlar.
CLASS_WEIGHT_POWER: float = 0.0

# === TF-IDF HİPERPARAMETRELERİ ===
TFIDF_MAX_FEATURES: int = 25000
TFIDF_NGRAM_RANGE: tuple[int, int] = (1, 2)

# === HİBRİT WORD2VEC (100d Yerel + 300d Hazır Mikolov = 400d) & BiLSTM ===
W2V_DOMAIN_DIM: int = 100
PRETRAINED_DIM: int = 300
W2V_EMBED_DIM: int = W2V_DOMAIN_DIM + PRETRAINED_DIM  # 400 boyutlu birleşik gömme uzayı
W2V_WINDOW: int = 5
W2V_MIN_COUNT: int = 4
W2V_EPOCHS: int = 10
MAX_VOCAB_SIZE: int = 44000  # GitHub 100MB dosya sınırının altında kalacak optimum sözlük boyutu

MAX_LEN: int = 48
HIDDEN_DIM: int = 160
NUM_LAYERS: int = 2
BATCH_SIZE: int = 128
EPOCHS: int = 14
LEARNING_RATE: float = 1.2e-3
PATIENCE: int = 4
