import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch
from gensim.models import Word2Vec

import config
from src.preprocess import TextPreprocessor
from src.train_w2v_lstm import BiLSTMClassifier

st.set_page_config(
    page_title="TweetEval Duygu Sınıflandırması",
    page_icon="💬",
    layout="wide",
)

SENTIMENT_STYLES = {
    "Negative": ("🔴 Negative (Olumsuz)", "#ff4b4b"),
    "Neutral": ("🟡 Neutral (Nötr)", "#f0ad4e"),
    "Positive": ("🟢 Positive (Olumlu)", "#21c354"),
}


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / e.sum()


@st.cache_resource
def load_all_artifacts():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    preprocessor = TextPreprocessor()
    vectorizer = joblib.load(config.MODELS_DIR / "tfidf_vectorizer.joblib")
    tfidf_model = joblib.load(config.MODELS_DIR / "best_tfidf_model.joblib")
    w2v_model = Word2Vec.load(str(config.MODELS_DIR / "word2vec.model"))

    ckpt = torch.load(
        config.MODELS_DIR / "bilstm_checkpoint.pt",
        map_location=device,
        weights_only=False,
    )
    lstm_model = BiLSTMClassifier(
        vocab_size=ckpt["vocab_size"],
        embed_dim=ckpt["embed_dim"],
        hidden_dim=ckpt["hidden_dim"],
        num_classes=ckpt["num_classes"],
    ).to(device)
    lstm_model.load_state_dict(ckpt["model_state_dict"])
    lstm_model.eval()

    return {
        "device": device,
        "preprocessor": preprocessor,
        "vectorizer": vectorizer,
        "tfidf_model": tfidf_model,
        "w2v_model": w2v_model,
        "lstm_model": lstm_model,
        "word2idx": ckpt["word2idx"],
        "label_names": ckpt["label_names"],
        "max_len": ckpt["max_len"],
    }


def predict_tfidf(clean_text: str, art: dict):
    vec = art["vectorizer"].transform([clean_text])
    model = art["tfidf_model"]
    pred_idx = int(model.predict(vec)[0])

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(vec)[0]
    else:
        scores = model.decision_function(vec)[0]
        probs = _softmax(np.asarray(scores, dtype=np.float64))

    return art["label_names"][pred_idx], probs


def predict_bilstm(tokens: list[str], art: dict):
    word2idx = art["word2idx"]
    max_len = art["max_len"]

    ids = [word2idx.get(tok, 1) for tok in tokens[:max_len]]
    if len(ids) < max_len:
        ids += [0] * (max_len - len(ids))

    tensor_x = torch.tensor([ids], dtype=torch.long, device=art["device"])
    with torch.no_grad():
        logits = art["lstm_model"](tensor_x)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

    pred_idx = int(np.argmax(probs))
    return art["label_names"][pred_idx], probs


def render_prediction_card(title: str, label: str, probs: np.ndarray, label_names: list[str]):
    display_text, color = SENTIMENT_STYLES.get(label, (label, "#4a90e2"))
    confidence = float(np.max(probs)) * 100

    st.markdown(f"### {title}")
    st.markdown(
        f"""
        <div style="padding:14px 18px; border-radius:10px; border-left:6px solid {color};
                    background-color:rgba(128,128,128,0.10); margin-bottom:12px;">
            <div style="font-size:20px; font-weight:700;">{display_text}</div>
            <div style="font-size:14px; opacity:0.85;">Güven Skoru: %{confidence:.1f}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    prob_df = pd.DataFrame(
        {"Duygu": label_names, "Olasılık": [round(float(p), 4) for p in probs]}
    ).set_index("Duygu")
    st.bar_chart(prob_df)


# === UYGULAMA BAŞLIĞI ===
st.title("💬 Sosyal Medya Paylaşımlarında Duygu Sınıflandırması")
st.caption("TweetEval (İngilizce) | TF-IDF + Klasik ML vs. Word2Vec + PyTorch BiLSTM")

try:
    artifacts = load_all_artifacts()
except FileNotFoundError as e:
    st.error(f"Model dosyaları bulunamadı. Önce `main.py` dosyasını çalıştırın.\n\nDetay: {e}")
    st.stop()

tfidf_cls_name = type(artifacts["tfidf_model"]).__name__

tab1, tab2, tab3 = st.tabs([
    "🔍 Canlı Tweet Analizi",
    "📊 Model Karşılaştırma & Grafikler",
    "🧠 Word2Vec Anlam Kaşifi",
])

# === SEKME 1: CANLI ANALİZ ===
with tab1:
    st.subheader("Hızlı Test Örnekleri")
    examples = {
        "Olumlu": "I absolutely love this new album, best thing I heard all year! #excited",
        "Olumsuz (Olumsuzluk Eki)": "I am not happy with this service at all, never buying again.",
        "Nötr": "@user The match starts at 8 PM tonight in London http://t.co/xyz",
        "Zor / Karma": "The graphics were amazing but the story was boring and disappointing.",
    }

    btn_cols = st.columns(len(examples))
    for col, (btn_label, sample_text) in zip(btn_cols, examples.items()):
        if col.button(btn_label, use_container_width=True):
            st.session_state["tweet_input"] = sample_text

    tweet_text = st.text_area(
        "İngilizce bir tweet yazın veya yukarıdan örnek seçin:",
        key="tweet_input",
        height=100,
        placeholder="Örn: This movie was not good at all...",
    )

    if st.button("Analiz Et", type="primary"):
        if not tweet_text.strip():
            st.warning("Lütfen analiz etmek için bir metin girin.")
        else:
            clean = artifacts["preprocessor"].clean_text(tweet_text)
            tokens = clean.split()

            if not tokens:
                st.warning("Temizlik sonrası analiz edilecek anlamlı İngilizce kelime kalmadı.")
            else:
                with st.expander("🧹 Ön İşleme (Preprocessing) Çıktısını Gör", expanded=True):
                    st.write(f"**Temizlenmiş Metin:** `{clean}`")
                    st.write(f"**Token Listesi:** `{tokens}`")

                tfidf_label, tfidf_probs = predict_tfidf(clean, artifacts)
                lstm_label, lstm_probs = predict_bilstm(tokens, artifacts)

                col1, col2 = st.columns(2)
                with col1:
                    render_prediction_card(
                        f"TF-IDF + {tfidf_cls_name}",
                        tfidf_label,
                        tfidf_probs,
                        artifacts["label_names"],
                    )
                with col2:
                    render_prediction_card(
                        "Word2Vec + BiLSTM",
                        lstm_label,
                        lstm_probs,
                        artifacts["label_names"],
                    )

                if tfidf_label != lstm_label:
                    st.info(
                        f"İki model bu tweette farklı tahmin üretti: "
                        f"**TF-IDF → {tfidf_label}**, **BiLSTM → {lstm_label}**."
                    )

# === SEKME 2: METRİKLER VE GRAFİKLER ===
with tab2:
    comp_path = config.OUTPUTS_DIR / "model_comparison.csv"
    if comp_path.exists():
        st.subheader("Test Seti Performans Karşılaştırması")
        st.dataframe(pd.read_csv(comp_path), use_container_width=True, hide_index=True)

    cm_path = config.OUTPUTS_DIR / "confusion_matrices.png"
    if cm_path.exists():
        st.subheader("Confusion Matrix Karşılaştırması")
        st.image(str(cm_path), use_container_width=True)

    c1, c2 = st.columns(2)
    eda_path = config.OUTPUTS_DIR / "eda_summary.png"
    curve_path = config.OUTPUTS_DIR / "lstm_training_curves.png"
    if eda_path.exists():
        with c1:
            st.subheader("Veri Keşfi (EDA)")
            st.image(str(eda_path), use_container_width=True)
    if curve_path.exists():
        with c2:
            st.subheader("BiLSTM Eğitim Eğrileri")
            st.image(str(curve_path), use_container_width=True)

    err_path = config.OUTPUTS_DIR / "error_analysis_lstm_wins.csv"
    if err_path.exists():
        st.subheader("Hata Analizi: TF-IDF Yanıldı, BiLSTM Doğru Bildi")
        st.dataframe(pd.read_csv(err_path).head(15), use_container_width=True, hide_index=True)

# === SEKME 3: WORD2VEC KAŞİFİ ===
with tab3:
    st.subheader("Eğitilmiş Word2Vec Kelime Vektörü Sorgulama")
    st.write("Modelin tweetlerden öğrendiği anlamsal yakınlıkları test edin (küçük harfle İngilizce kelime girin).")

    w_col1, w_col2 = st.columns([3, 1])
    with w_col1:
        query_word = st.text_input("Kelime:", value="sad").strip().lower()
    with w_col2:
        top_n = st.slider("Komşu sayısı", min_value=3, max_value=15, value=8)

    if query_word:
        wv = artifacts["w2v_model"].wv
        if query_word in wv:
            similars = wv.most_similar(query_word, topn=top_n)
            sim_df = pd.DataFrame(similars, columns=["Benzer Kelime", "Kosinüs Benzerliği"])
            sim_df["Kosinüs Benzerliği"] = sim_df["Kosinüs Benzerliği"].round(4)

            c_left, c_right = st.columns([1, 2])
            with c_left:
                st.dataframe(sim_df, use_container_width=True, hide_index=True)
            with c_right:
                st.bar_chart(sim_df.set_index("Benzer Kelime"))
        else:
            st.warning(f"`{query_word}` kelimesi eğitim sözlüğünde bulunamadı (veya 2'den az geçti).")