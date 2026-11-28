import joblib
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


def _compute_metrics(y_true, y_pred, model_name):
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {
        "Model": model_name,
        "Accuracy": round(acc, 4),
        "Macro Precision": round(prec, 4),
        "Macro Recall": round(rec, 4),
        "Macro F1": round(f1, 4),
    }


def evaluate_all(test_raw_texts, test_clean_texts, test_tokens, y_test, tfidf_name):
    print("\n--- [FAZ 5] Test Seti Değerlendirme ve Karşılaştırma ---")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. TF-IDF Tahminleri
    vectorizer = joblib.load(config.MODELS_DIR / "tfidf_vectorizer.joblib")
    tfidf_model = joblib.load(config.MODELS_DIR / "best_tfidf_model.joblib")
    tfidf_preds = tfidf_model.predict(vectorizer.transform(test_clean_texts))

    # 2. Word2Vec + BiLSTM Tahminleri
    ckpt = torch.load(config.MODELS_DIR / "bilstm_checkpoint.pt", map_location=device, weights_only=False)
    label_names = ckpt["label_names"]

    lstm_model = BiLSTMClassifier(
        vocab_size=ckpt["vocab_size"],
        embed_dim=ckpt["embed_dim"],
        hidden_dim=ckpt["hidden_dim"],
        num_classes=ckpt["num_classes"],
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

    # 3. Karşılaştırma Tablosu
    results_df = pd.DataFrame([
        _compute_metrics(y_test, tfidf_preds, f"TF-IDF + {tfidf_name}"),
        _compute_metrics(y_test, lstm_preds, "Word2Vec + BiLSTM"),
    ])
    print("\n" + results_df.to_string(index=False))
    results_df.to_csv(config.OUTPUTS_DIR / "model_comparison.csv", index=False)

    # 4. Yan Yana Confusion Matrix Görseli
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, preds, title in [
        (axes[0], tfidf_preds, f"TF-IDF + {tfidf_name}"),
        (axes[1], lstm_preds, "Word2Vec + BiLSTM"),
    ]:
        cm = confusion_matrix(y_test, preds)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=label_names, yticklabels=label_names, ax=ax)
        ax.set_title(title)
        ax.set_xlabel("Tahmin Edilen")
        ax.set_ylabel("Gerçek")

    plt.tight_layout()
    plt.savefig(config.OUTPUTS_DIR / "confusion_matrices.png", dpi=150)
    plt.close()

    # 5. Word2Vec Anlamsal Benzerlik Testi (Rapor için kanıt)
    w2v = Word2Vec.load(str(config.MODELS_DIR / "word2vec.model"))
    print("\n--- Word2Vec Anlam Testi (En Yakın 5 Kelime) ---")
    for probe in ["happy", "good", "bad", "love", "sad"]:
        if probe in w2v.wv:
            similars = [f"{w} ({s:.2f})" for w, s in w2v.wv.most_similar(probe, topn=5)]
            print(f"  '{probe}' -> {', '.join(similars)}")

    # 6. Hata Analizi (TF-IDF'in yanılıp LSTM'in bildiği örnekler)
    error_df = pd.DataFrame({
        "tweet": test_raw_texts,
        "true_label": [label_names[i] for i in y_test],
        "tfidf_pred": [label_names[i] for i in tfidf_preds],
        "lstm_pred": [label_names[i] for i in lstm_preds],
    })
    lstm_wins = error_df[(error_df["tfidf_pred"] != error_df["true_label"]) & (error_df["lstm_pred"] == error_df["true_label"])]
    lstm_wins.head(30).to_csv(config.OUTPUTS_DIR / "error_analysis_lstm_wins.csv", index=False)
    print(f"\nHata analizi kaydedildi -> outputs/error_analysis_lstm_wins.csv ({len(lstm_wins)} örnek bulundu)")