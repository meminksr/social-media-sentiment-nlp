"""
TF-IDF ve Klasik Makine Öğrenmesi Modelleri Eğitim Modülü.

N-Gram TF-IDF özniteliklerini çıkarır, yumuşatılmış sınıf ağırlıklarıyla
Logistic Regression ve LinearSVC modellerini eğitir ve doğrulama kümesinde
en yüksek performansı veren modeli seçerek diske kaydeder.
"""

from typing import List, Optional
import numpy as np
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight
import config


def train_tfidf_models(
    train_texts: List[str],
    y_train: np.ndarray,
    val_texts: List[str],
    y_val: np.ndarray
) -> str:
    """
    TF-IDF vektörleştiriciyi fit eder ve klasik ML modellerini eğitir.

    Args:
        train_texts (List[str]): Eğitim metinleri.
        y_train (np.ndarray): Eğitim etiketleri.
        val_texts (List[str]): Doğrulama metinleri.
        y_val (np.ndarray): Doğrulama etiketleri.

    Returns:
        str: Doğrulama kümesinde seçilen en iyi modelin adı.
    """
    print("\n--- [FAZ 3] TF-IDF + Klasik ML Eğitimi ---")

    vectorizer = TfidfVectorizer(
        max_features=config.TFIDF_MAX_FEATURES,
        ngram_range=config.TFIDF_NGRAM_RANGE,
        sublinear_tf=True,
        min_df=2,
    )

    # Veri sızıntısını önlemek için: Sadece train üzerinde fit, val üzerinde transform
    X_train = vectorizer.fit_transform(train_texts)
    X_val = vectorizer.transform(val_texts)

    if config.CLASS_WEIGHT_POWER > 0:
        classes = np.unique(y_train)
        raw_weights = compute_class_weight("balanced", classes=classes, y=y_train)
        smooth_weights = {int(c): float(w ** config.CLASS_WEIGHT_POWER) for c, w in zip(classes, raw_weights)}
    else:
        smooth_weights = None

    candidates = {
        "LogisticRegression": LogisticRegression(
            C=0.8, max_iter=1000, class_weight=smooth_weights, random_state=config.SEED
        ),
        "LinearSVM": LinearSVC(
            C=0.25, class_weight=smooth_weights, random_state=config.SEED
        ),
    }

    best_name: Optional[str] = None
    best_model = None
    best_score: float = -1.0

    for name, clf in candidates.items():
        clf.fit(X_train, y_train)
        val_preds = clf.predict(X_val)
        val_acc = float(accuracy_score(y_val, val_preds))
        macro_f1 = float(f1_score(y_val, val_preds, average="macro"))
        composite = 0.6 * val_acc + 0.4 * macro_f1
        print(f"  {name} -> Val Accuracy: {val_acc:.4f} | Val Macro F1: {macro_f1:.4f}")

        if composite > best_score:
            best_score = composite
            best_name = name
            best_model = clf

    joblib.dump(vectorizer, config.MODELS_DIR / "tfidf_vectorizer.joblib")
    joblib.dump(best_model, config.MODELS_DIR / "best_tfidf_model.joblib")
    print(f"  En iyi TF-IDF modeli kaydedildi: {best_name}")

    return str(best_name)
