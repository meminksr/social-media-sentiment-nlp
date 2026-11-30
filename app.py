"""
Streamlit Web Arayüzü Modülü.

TweetEval duygu analizi modelleri için interaktif web paneli sağlar:
- Canlı Tweet Analizi & Attention Isı Haritası (Heatmap)
- Model Karşılaştırma & Confusion Matrix Grafikleri
- Word2Vec Kelime Vektörü Semantik Kaşifi
"""

from typing import List, Tuple, Dict, Any
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch
from gensim.models import Word2Vec

import config
from src.preprocess import TextPreprocessor
from src.train_w2v_lstm import BiLSTMClassifier

# Sayfa Yapılandırması
st.set_page_config(
    page_title="TweetEval Duygu Sınıflandırması",
    page_icon="💬",
    layout="wide",
)

SENTIMENT_STYLES: Dict[str, Tuple[str, str]] = {
    "Negative": ("🔴 Negative (Olumsuz)", "#ef4444"),
    "Neutral": ("🟡 Neutral (Nötr)", "#f59e0b"),
    "Positive": ("🟢 Positive (Olumlu)", "#22c55e"),
}


def _softmax(x: np.ndarray) -> np.ndarray:
    """NumPy dizisi için sayısal olarak kararlı softmax hesaplar."""
    e = np.exp(x - np.max(x))
    return e / e.sum()


@st.cache_resource
def load_all_artifacts() -> Dict[str, Any]:
    """Eğitilmiş model nesnelerini ve öznitelik çıkarıcıları önbelleğe alarak yükler."""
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


def predict_tfidf(clean_text: str, art: Dict[str, Any]) -> Tuple[str, np.ndarray]:
    """TF-IDF modeliyle tahmin üretir ve sınıf olasılıklarını döndürür."""
    vec = art["vectorizer"].transform([clean_text])
    model = art["tfidf_model"]
    pred_idx = int(model.predict(vec)[0])

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(vec)[0]
    else:
        scores = model.decision_function(vec)[0]
        probs = _softmax(np.asarray(scores, dtype=np.float64))

    return art["label_names"][pred_idx], probs


def predict_bilstm(tokens: List[str], art: Dict[str, Any]) -> Tuple[str, np.ndarray, np.ndarray]:
    """BiLSTM modeliyle tahmin ve kelime bazlı Self-Attention ağırlıklarını üretir."""
    word2idx = art["word2idx"]
    max_len = art["max_len"]

    ids = [word2idx.get(tok, 1) for tok in tokens[:max_len]]
    seq_len = len(ids)
    if len(ids) < max_len:
        ids += [0] * (max_len - len(ids))

    tensor_x = torch.tensor([ids], dtype=torch.long, device=art["device"])
    with torch.no_grad():
        logits, attn_weights = art["lstm_model"](tensor_x, return_attention=True)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        attn = attn_weights.cpu().numpy()[0][:seq_len]
        if attn.sum() > 0:
            attn = attn / attn.sum()

    pred_idx = int(np.argmax(probs))
    return art["label_names"][pred_idx], probs, attn


def render_prediction_card(title: str, label: str, probs: np.ndarray, label_names: List[str]) -> None:
    """Tahmin sonucunu renkli kart ve çubuk grafik ile görselleştirir."""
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


def render_attention_heatmap(tokens: List[str], attn_weights: np.ndarray, pred_label: str) -> None:
    """BiLSTM Self-Attention ağırlıklarını kelime bazlı dinamik ısı haritasıyla (Heatmap) sunar."""
    max_w = float(np.max(attn_weights)) if len(attn_weights) > 0 and np.max(attn_weights) > 0 else 1.0

    color_map = {
        "Negative": (239, 68, 68),   # Kırmızı
        "Positive": (34, 197, 94),   # Yeşil
        "Neutral": (245, 158, 11),   # Amber / Turuncu
    }
    r, g, b = color_map.get(pred_label, (59, 130, 246))

    spans = []
    for tok, w in zip(tokens, attn_weights):
        rel_intensity = float(w) / max_w
        alpha = round(0.15 + 0.75 * rel_intensity, 2)
        pct = round(float(w) * 100, 1)
        border = f"border: 2px solid rgba({r},{g},{b},0.85);" if rel_intensity > 0.5 else "border: 1px solid rgba(128,128,128,0.25);"
        font_weight = "700" if rel_intensity > 0.5 else "500"

        span_html = (
            f'<span style="display:inline-block; margin:4px; padding:6px 12px; border-radius:8px; '
            f'background-color:rgba({r},{g},{b},{alpha}); {border} color:#0f172a; '
            f'font-size:15px; font-weight:{font_weight}; text-align:center; vertical-align:middle;">'
            f'{tok}'
            f'<span style="display:block; font-size:10.5px; opacity:0.85; font-weight:600; margin-top:2px;">%{pct}</span>'
            f'</span>'
        )
        spans.append(span_html)

    container_html = (
        f'<div style="padding:16px 20px; border-radius:12px; background-color:rgba(128,128,128,0.07); '
        f'border:1px solid rgba(128,128,128,0.25); margin-top:10px; margin-bottom:14px; line-height:2.2;">'
        f'{"".join(spans)}'
        f'</div>'
    )
    st.html(container_html)


# === UYGULAMA GÖVDESİ ===
st.title("💬 Sosyal Medya Paylaşımlarında Duygu Sınıflandırması")
st.caption("TweetEval (İngilizce) | TF-IDF vs. Word2Vec + BiLSTM (Self-Attention & Heatmap)")

try:
    artifacts = load_all_artifacts()
except FileNotFoundError as e:
    st.error(f"Model dosyaları bulunamadı. Lütfen önce `main.py` dosyasını çalıştırın.\n\nDetay: {e}")
    st.stop()

tfidf_cls_name = type(artifacts["tfidf_model"]).__name__

tab1, tab2, tab3 = st.tabs([
    "🔍 Canlı Tweet Analizi & Heatmap",
    "📊 Kapsamlı Karşılaştırma & Hata Analizi",
    "🧠 Word2Vec Anlam Kaşifi",
])

# ----------------- TAB 1: CANLI TWEET ANALİZİ -----------------
with tab1:
    st.subheader("Hızlı Test Örnekleri (Emojili & İfadeli)")
    examples = {
        "Olumlu (Emoji)": "I absolutely love this new album, best thing I heard all year! 😍🔥 #excited",
        "Olumsuz (Emoji + Negation)": "I am not happy with this terrible service at all, never buying again 😡 :(",
        "Uzatılmış Kelime (Normalizasyon)": "This movie was sooooo boring and disappointing, I literally fell asleep... 😴",
        "Nötr (Haber Tweeti)": "@user The Champions League match starts at 8 PM tonight in London http://t.co/xyz",
    }

    btn_cols = st.columns(len(examples))
    for col, (btn_label, sample_text) in zip(btn_cols, examples.items()):
        if col.button(btn_label, use_container_width=True):
            st.session_state["tweet_input"] = sample_text

    tweet_text = st.text_area(
        "İngilizce bir tweet yazın veya yukarıdan örnek seçin (Emoji ve ifadeler desteklenir):",
        key="tweet_input",
        height=100,
        placeholder="Örn: The concert was awesome but the sound was not good 😡...",
    )

    if st.button("Analiz Et", type="primary"):
        if not tweet_text.strip():
            st.warning("Lütfen analiz etmek için bir metin girin.")
        else:
            clean = artifacts["preprocessor"].clean_text(tweet_text)
            tokens = clean.split()

            if not tokens:
                st.warning("Temizlik sonrası analiz edilecek anlamlı kelime kalmadı.")
            else:
                with st.expander("🧹 Gelişmiş Ön İşleme (Preprocessing & Demojize) Çıktısını Gör", expanded=False):
                    st.write(f"**Temizlenmiş & Çözümlenmiş Metin:** `{clean}`")
                    st.write(f"**Token Listesi:** `{tokens}`")

                tfidf_label, tfidf_probs = predict_tfidf(clean, artifacts)
                lstm_label, lstm_probs, attn_weights = predict_bilstm(tokens, artifacts)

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
                        "Word2Vec + BiLSTM (Self-Attention)",
                        lstm_label,
                        lstm_probs,
                        artifacts["label_names"],
                    )

                if tfidf_label != lstm_label:
                    st.info(
                        f" İki model bu tweette farklı tahmin üretti: "
                        f"**TF-IDF → {tfidf_label}**, **BiLSTM → {lstm_label}**."
                    )

                # Canlı Isı Haritası (Heatmap)
                st.markdown("#### 🔥 Canlı Attention Heatmap (Kelime Vurgulama)")
                st.caption("Kelimelerin üzerindeki renk yoğunluğu ve yüzde katsayısı, BiLSTM modelinin o kelimeye ayırdığı dikkat oranını gösterir:")
                render_attention_heatmap(tokens[:len(attn_weights)], attn_weights, lstm_label)

                # Sayısal Çubuk Grafik Dağılımı
                st.markdown("##### 📊 Kelime Bazlı Sayısal Attention Dağılımı")
                attn_df = pd.DataFrame({
                    "Kelime": tokens[:len(attn_weights)],
                    "Attention Ağırlığı (%)": [round(float(a) * 100, 2) for a in attn_weights]
                }).set_index("Kelime")
                st.bar_chart(attn_df)

# ----------------- TAB 2: MODEL KARŞILAŞTIRMA -----------------
with tab2:
    comp_path = config.OUTPUTS_DIR / "model_comparison.csv"
    if comp_path.exists():
        st.subheader("1. Genel Test Seti Performansı")
        st.dataframe(pd.read_csv(comp_path), use_container_width=True, hide_index=True)

    class_path = config.OUTPUTS_DIR / "class_metrics_comparison.csv"
    if class_path.exists():
        st.subheader("2. Sınıf Bazlı Performans Karşılaştırması (Negative, Neutral, Positive)")
        st.dataframe(pd.read_csv(class_path), use_container_width=True, hide_index=True)

    cm_path = config.OUTPUTS_DIR / "confusion_matrices.png"
    if cm_path.exists():
        st.subheader("3. Confusion Matrix Karşılaştırması")
        st.image(str(cm_path), use_container_width=True)

    c1, c2 = st.columns(2)
    eda_path = config.OUTPUTS_DIR / "eda_summary.png"
    curve_path = config.OUTPUTS_DIR / "lstm_training_curves.png"
    if eda_path.exists():
        with c1:
            st.subheader("4. Veri Keşfi (EDA)")
            st.image(str(eda_path), use_container_width=True)
    if curve_path.exists():
        with c2:
            st.subheader("5. BiLSTM Eğitim Eğrileri")
            st.image(str(curve_path), use_container_width=True)

    st.divider()
    st.subheader("6. Kapsamlı ve Çift Yönlü Hata Analizi")
    summary_path = config.OUTPUTS_DIR / "error_analysis_summary.csv"
    if summary_path.exists():
        st.dataframe(pd.read_csv(summary_path), use_container_width=True, hide_index=True)

    err_choice = st.radio(
        "İncelemek istediğiniz hata grubunu seçin:",
        [
            "BiLSTM Kazandı (TF-IDF Yanıldı)",
            "TF-IDF Kazandı (BiLSTM Yanıldı)",
            "İki Modelin de Yanıldığı Tweetler (Both Failed)",
        ],
        horizontal=True,
    )

    file_mapping = {
        "BiLSTM Kazandı (TF-IDF Yanıldı)": "error_analysis_lstm_wins.csv",
        "TF-IDF Kazandı (BiLSTM Yanıldı)": "error_analysis_tfidf_wins.csv",
        "İki Modelin de Yanıldığı Tweetler (Both Failed)": "error_analysis_both_failed.csv",
    }

    target_file = config.OUTPUTS_DIR / file_mapping[err_choice]
    if target_file.exists():
        err_df = pd.read_csv(target_file)
        st.write(f"**Toplam Bulunan Tweet Sayısı:** {len(err_df)}")
        st.dataframe(err_df.head(25), use_container_width=True, hide_index=True)

# ----------------- TAB 3: WORD2VEC ANLAM KAŞİFİ -----------------
with tab3:
    st.subheader("Eğitilmiş Word2Vec Kelime Vektörü Sorgulama")
    st.write("Modelin tweetlerden öğrendiği anlamsal yakınlıkları test edin (küçük harfle İngilizce kelime girin).")

    w_col1, w_col2 = st.columns([3, 1])
    with w_col1:
        query_word = st.text_input("Kelime:", value="happy").strip().lower()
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
