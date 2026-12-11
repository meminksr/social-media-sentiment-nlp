"""
Model Değerlendirme, Karşılaştırma ve Hata Analizi Modülü.

Test kümesi üzerinde TF-IDF ve BiLSTM modellerini değerlendirir, metrikleri
hesaplar, Confusion Matrix görselini oluşturur ve çift yönlü hata analizi raporlar.
"""

from typing import List, Dict, Any
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from torch.utils.data import DataLoader
from gensim.models import Word2Vec
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import config
from src.train_w2v_lstm import TweetDataset, BiLSTMClassifier


def _compute_metrics(y_true: Any, y_pred: Any, model_name: str) -> Dict[str, Any]:
    """Model tahminlerine ait doğruluk, kesinlik, duyarlılık ve macro F1 metriklerini hesaplar."""
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {
        "Model": model_name,
        "Accuracy": round(acc, 4),
        "Macro Precision": round(prec, 4),
        "Macro Recall": round(rec, 4),
        "Macro F1": round(f1, 4),
    }


def evaluate_all(
    test_raw_texts: List[str],
    test_clean_texts: List[str],
    test_tokens: List[List[str]],
    y_test: Any,
    tfidf_name: str
) -> None:
    """Tüm modelleri bağımsız test kümesinde değerlendirir ve sonuçları kaydeder."""
    print("\n--- [FAZ 5] Test Seti Değerlendirme ve Kapsamlı Karşılaştırma ---")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # TF-IDF Modeli Tahminleri
    vectorizer = joblib.load(config.MODELS_DIR / "tfidf_vectorizer.joblib")
    tfidf_model = joblib.load(config.MODELS_DIR / "best_tfidf_model.joblib")
    tfidf_preds = tfidf_model.predict(vectorizer.transform(test_clean_texts))

    # Word2Vec + BiLSTM Tahminleri
    ckpt = torch.load(config.MODELS_DIR / "bilstm_checkpoint.pt", map_location=device, weights_only=False)
    label_names: List[str] = ckpt["label_names"]

    lstm_model = BiLSTMClassifier(
        vocab_size=ckpt["vocab_size"],
        embed_dim=ckpt["embed_dim"],
        hidden_dim=ckpt["hidden_dim"],
        num_classes=ckpt["num_classes"],
        num_layers=ckpt.get("num_layers", config.NUM_LAYERS),
    ).to(device)
    lstm_model.load_state_dict(ckpt["model_state_dict"])
    lstm_model.eval()

    test_loader = DataLoader(
        TweetDataset(test_tokens, y_test, ckpt["word2idx"], ckpt["max_len"]),
        batch_size=config.BATCH_SIZE,
        shuffle=False,
    )

    lstm_preds = []
    with torch.no_grad():
        for batch_x, _ in test_loader:
            logits = lstm_model(batch_x.to(device))
            lstm_preds.extend(logits.argmax(dim=1).cpu().numpy())

    # Genel Metrikler
    results_df = pd.DataFrame([
        _compute_metrics(y_test, tfidf_preds, f"TF-IDF + {tfidf_name}"),
        _compute_metrics(y_test, lstm_preds, "Word2Vec + BiLSTM (Self-Attention)"),
    ])
    print("\n[GENEL METRİKLER]")
    print(results_df.to_string(index=False))
    results_df.to_csv(config.OUTPUTS_DIR / "model_comparison.csv", index=False)

    # Sınıf Bazlı Detaylı Metrikler
    prec_tfidf, rec_tfidf, f1_tfidf, sup = precision_recall_fscore_support(y_test, tfidf_preds, average=None)
    prec_lstm, rec_lstm, f1_lstm, _ = precision_recall_fscore_support(y_test, lstm_preds, average=None)

    class_metrics = []
    for idx, cname in enumerate(label_names):
        class_metrics.append({
            "Sınıf": cname,
            "Destek (Örnek)": int(sup[idx]),
            "TF-IDF F1": round(f1_tfidf[idx], 4),
            "BiLSTM F1": round(f1_lstm[idx], 4),
            "TF-IDF Precision": round(prec_tfidf[idx], 4),
            "BiLSTM Precision": round(prec_lstm[idx], 4),
            "TF-IDF Recall": round(rec_tfidf[idx], 4),
            "BiLSTM Recall": round(rec_lstm[idx], 4),
        })
    class_metrics_df = pd.DataFrame(class_metrics)
    print("\n[SINIF BAZLI METRİKLER]")
    print(class_metrics_df.to_string(index=False))
    class_metrics_df.to_csv(config.OUTPUTS_DIR / "class_metrics_comparison.csv", index=False)

    # Karşılaştırmalı Confusion Matrix Görseli
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, preds, title in [
        (axes[0], tfidf_preds, f"TF-IDF + {tfidf_name}"),
        (axes[1], lstm_preds, "Word2Vec + BiLSTM (Self-Attention)"),
    ]:
        cm = confusion_matrix(y_test, preds)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=label_names, yticklabels=label_names, ax=ax)
        ax.set_title(title)
        ax.set_xlabel("Tahmin Edilen")
        ax.set_ylabel("Gerçek")

    plt.tight_layout()
    plt.savefig(config.OUTPUTS_DIR / "confusion_matrices.png", dpi=150)
    plt.close()

    # Word2Vec Anlamsal Benzerlik Testi
    w2v = Word2Vec.load(str(config.MODELS_DIR / "word2vec.model"))
    print("\n--- Word2Vec Anlam Testi (En Yakın 5 Kelime) ---")
    for probe in ["happy", "good", "bad", "love", "sad"]:
        if probe in w2v.wv:
            similars = [f"{w} ({s:.2f})" for w, s in w2v.wv.most_similar(probe, topn=5)]
            print(f"  '{probe}' -> {', '.join(similars)}")

    # Kapsamlı ve Çift Yönlü Hata Analizi
    print("\n--- Kapsamlı Hata Analizi ve Nötr Sınıf İncelemesi ---")
    error_df = pd.DataFrame({
        "tweet": test_raw_texts,
        "true_label": [label_names[i] for i in y_test],
        "tfidf_pred": [label_names[i] for i in tfidf_preds],
        "lstm_pred": [label_names[i] for i in lstm_preds],
    })

    #  BiLSTM Kazandı
    lstm_wins = error_df[(error_df["tfidf_pred"] != error_df["true_label"]) & (error_df["lstm_pred"] == error_df["true_label"])]
    lstm_wins.to_csv(config.OUTPUTS_DIR / "error_analysis_lstm_wins.csv", index=False)

    #  TF-IDF Kazandı
    tfidf_wins = error_df[(error_df["tfidf_pred"] == error_df["true_label"]) & (error_df["lstm_pred"] != error_df["true_label"])]
    tfidf_wins.to_csv(config.OUTPUTS_DIR / "error_analysis_tfidf_wins.csv", index=False)

    #  İki Modelin de Yanıldığı Örnekler
    both_failed = error_df[(error_df["tfidf_pred"] != error_df["true_label"]) & (error_df["lstm_pred"] != error_df["true_label"])]
    both_failed.to_csv(config.OUTPUTS_DIR / "error_analysis_both_failed.csv", index=False)

    #  Nötr Sınıf Analizi
    neutral_true = error_df[error_df["true_label"] == "Neutral"]
    neutral_confused_tfidf = int((neutral_true["tfidf_pred"] != "Neutral").sum())
    neutral_confused_lstm = int((neutral_true["lstm_pred"] != "Neutral").sum())

    error_summary = pd.DataFrame([
        {"Durum": "BiLSTM Doğru Bildi, TF-IDF Yanıldı (BiLSTM Wins)", "Tweet Sayısı": len(lstm_wins)},
        {"Durum": "TF-IDF Doğru Bildi, BiLSTM Yanıldı (TF-IDF Wins)", "Tweet Sayısı": len(tfidf_wins)},
        {"Durum": "İki Modelin de Yanıldığı Tweetler (Both Failed)", "Tweet Sayısı": len(both_failed)},
        {"Durum": "Gerçek Nötr Olup TF-IDF'in Yanıldığı Tweetler", "Tweet Sayısı": neutral_confused_tfidf},
        {"Durum": "Gerçek Nötr Olup BiLSTM'in Yanıldığı Tweetler", "Tweet Sayısı": neutral_confused_lstm},
    ])
    print(error_summary.to_string(index=False))
    error_summary.to_csv(config.OUTPUTS_DIR / "error_analysis_summary.csv", index=False)

    #  Hız (Latency) ve Güven Eşiği (Human-in-the-Loop) Analizi
    compute_confidence_and_latency(
        test_clean_texts=test_clean_texts,
        test_tokens=test_tokens,
        y_test=y_test,
        vectorizer=vectorizer,
        tfidf_model=tfidf_model,
        lstm_model=lstm_model,
        word2idx=ckpt["word2idx"],
        max_len=ckpt["max_len"],
        device=device,
    )


def compute_confidence_and_latency(
    test_clean_texts: List[str],
    test_tokens: List[List[str]],
    y_test: Any,
    vectorizer: Any,
    tfidf_model: Any,
    lstm_model: BiLSTMClassifier,
    word2idx: Dict[str, int],
    max_len: int,
    device: torch.device,
) -> None:
    """
    TF-IDF ve BiLSTM modellerinin çıkarım hızını (ms/tweet) ve BiLSTM için
    güven eşiği (Confidence Threshold / Human-in-the-Loop) analizini kaydeder.
    """
    n_samples = len(test_clean_texts)
    tfidf_cls_name = type(tfidf_model).__name__

    # TF-IDF çıkarım hızı ölçümü
    t0 = time.perf_counter()
    _ = tfidf_model.predict(vectorizer.transform(test_clean_texts))
    tfidf_sec = max(time.perf_counter() - t0, 1e-9)

    # BiLSTM çıkarım hızı ve sınıf olasılıkları
    loader = DataLoader(
        TweetDataset(test_tokens, y_test, word2idx, max_len),
        batch_size=128,
        shuffle=False,
    )
    prob_batches = []
    lstm_model.eval()
    t1 = time.perf_counter()
    with torch.no_grad():
        for batch_x, _ in loader:
            logits = lstm_model(batch_x.to(device))
            prob_batches.append(torch.softmax(logits, dim=1).cpu().numpy())
    lstm_sec = max(time.perf_counter() - t1, 1e-9)

    tfidf_size_mb = (
        (config.MODELS_DIR / "best_tfidf_model.joblib").stat().st_size
        + (config.MODELS_DIR / "tfidf_vectorizer.joblib").stat().st_size
    ) / (1024 * 1024)
    bilstm_size_mb = (config.MODELS_DIR / "bilstm_checkpoint.pt").stat().st_size / (1024 * 1024)

    latency_df = pd.DataFrame([
        {
            "Model": f"TF-IDF + {tfidf_cls_name}",
            "Gecikme (ms/tweet)": round((tfidf_sec * 1000) / n_samples, 4),
            "Hız (tweet/sn)": int(round(n_samples / tfidf_sec)),
            "Model Boyutu (MB)": round(tfidf_size_mb, 2),
        },
        {
            "Model": "Word2Vec + BiLSTM (Self-Attention)",
            "Gecikme (ms/tweet)": round((lstm_sec * 1000) / n_samples, 4),
            "Hız (tweet/sn)": int(round(n_samples / lstm_sec)),
            "Model Boyutu (MB)": round(bilstm_size_mb, 2),
        },
    ])
    latency_df.to_csv(config.OUTPUTS_DIR / "latency_benchmark.csv", index=False)

    probs = np.vstack(prob_batches)
    preds = probs.argmax(axis=1)
    confs = probs.max(axis=1)
    y_arr = np.asarray(y_test)

    threshold_rows = []
    for thr in [0.00, 0.70, 0.80, 0.85, 0.90, 0.95]:
        mask = confs >= thr
        covered = int(mask.sum())
        cov_pct = round(float(mask.mean()) * 100, 1)
        acc_pct = round(float(accuracy_score(y_arr[mask], preds[mask])) * 100, 2) if covered > 0 else 0.0
        threshold_rows.append({
            "Güven Eşiği": f">= %{int(thr * 100)}" if thr > 0 else "Tümü (%0)",
            "Otomatik Kapsam (%)": cov_pct,
            "Kapsanan Tweet": covered,
            "Doğruluk (%)": acc_pct,
            "İnsana Yönlendirilen (%)": round(100.0 - cov_pct, 1),
        })

    conf_df = pd.DataFrame(threshold_rows)
    conf_df.to_csv(config.OUTPUTS_DIR / "confidence_thresholds.csv", index=False)
    print("\n--- Hız ve Güven Eşiği Analizi Kaydedildi ---")
    print(latency_df.to_string(index=False))
    print(conf_df.to_string(index=False))
