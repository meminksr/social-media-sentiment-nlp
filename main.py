import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import config
from src.data_loader import load_data
from src.preprocess import TextPreprocessor
from src.train_tfidf import train_tfidf_models
from src.train_w2v_lstm import train_w2v_lstm
from src.evaluate import evaluate_all


def run_eda(train_df, label_names):
    print("--- [FAZ 1] Veri Keşfi (EDA) ---")
    print(f"  Train örnek sayısı: {len(train_df)}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Sınıf dağılımı
    counts = train_df["label"].value_counts().sort_index()
    sns.barplot(x=[label_names[i] for i in counts.index], y=counts.values, ax=axes[0])
    axes[0].set_title("Eğitim Seti Sınıf Dağılımı")
    axes[0].set_ylabel("Tweet Sayısı")

    # Kelime uzunluğu dağılımı
    word_lens = train_df["text"].str.split().str.len()
    sns.histplot(word_lens, bins=30, ax=axes[1], color="coral")
    axes[1].axvline(config.MAX_LEN, color="black", linestyle="--", label=f"MAX_LEN={config.MAX_LEN}")
    axes[1].set_title("Tweet Kelime Uzunluğu Dağılımı")
    axes[1].set_xlabel("Kelime Sayısı")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(config.OUTPUTS_DIR / "eda_summary.png", dpi=150)
    plt.close()
    print(f"  %95'lik kelime uzunluğu dilimi: {word_lens.quantile(0.95):.0f} kelime")


def main():
    # Faz 1: Veri Yükleme ve EDA
    train_df, val_df, test_df, label_names = load_data()
    run_eda(train_df, label_names)

    # Faz 2: Ön İşleme
    print("\n--- [FAZ 2] Metin Ön İşleme ---")
    prep = TextPreprocessor()
    train_clean = [prep.clean_text(t) for t in train_df["text"]]
    val_clean = [prep.clean_text(t) for t in val_df["text"]]
    test_clean = [prep.clean_text(t) for t in test_df["text"]]

    print(f"  Örnek Ham   : {train_df['text'].iloc[0]}")
    print(f"  Örnek Temiz : {train_clean[0]}")

    train_tokens = [t.split() for t in train_clean]
    val_tokens = [t.split() for t in val_clean]
    test_tokens = [t.split() for t in test_clean]

    # Faz 3: TF-IDF Modeli
    best_tfidf_name = train_tfidf_models(
        train_clean, train_df["label"].values,
        val_clean, val_df["label"].values,
    )

    # Faz 4: Word2Vec + BiLSTM Modeli
    train_w2v_lstm(
        train_tokens, train_df["label"].values,
        val_tokens, val_df["label"].values,
        label_names,
    )

    # Faz 5: Test ve Hata Analizi
    evaluate_all(
        test_df["text"].values,
        test_clean,
        test_tokens,
        test_df["label"].values,
        best_tfidf_name,
    )

    print("\nTüm fazlar tamamlandı! Grafik ve tablolar için 'outputs/' klasörünü inceleyebilirsin.")


if __name__ == "__main__":
    main()