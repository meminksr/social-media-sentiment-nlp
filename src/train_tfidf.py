"""
TF-IDF ve Klasik Makine Öğrenmesi Modelleri Eğitim Modülü.

N-Gram TF-IDF özniteliklerini çıkarır, Logistic Regression ve LinearSVC
modellerini eğitir ve doğrulama kümesinde en yüksek performansı veren
modeli seçerek diske kaydeder.
"""

from typing import List, Optional
import numpy as np
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score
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

    candidates = {
        "LogisticRegression": LogisticRegression(
            C=1.0, max_iter=1000, random_state=config.SEED
        ),
        "LinearSVM": LinearSVC(
            C=0.5, random_state=config.SEED
        ),
    }

    best_name: Optional[str] = None
    best_model = None
    best_acc: float = -1.0

    for name, clf in candidates.items():
        clf.fit(X_train, y_train)
        val_preds = clf.predict(X_val)
        val_acc = float(accuracy_score(y_val, val_preds))
        macro_f1 = float(f1_score(y_val, val_preds, average="macro"))
        print(f"  {name} -> Val Accuracy: {val_acc:.4f} | Val Macro F1: {macro_f1:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            best_name = name
            best_model = clf

    joblib.dump(vectorizer, config.MODELS_DIR / "tfidf_vectorizer.joblib")
    joblib.dump(best_model, config.MODELS_DIR / "best_tfidf_model.joblib")
    print(f"  En iyi TF-IDF modeli kaydedildi: {best_name} (Val Acc: {best_acc:.4f})")

    return str(best_name)
