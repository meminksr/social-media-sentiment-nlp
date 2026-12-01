"""
Metin Ön İşleme (Preprocessing) Modülü.

Sosyal medya paylaşımlarındaki gürültüyü ayıklarken; emojileri (demojize),
ASCII ifadeleri, İngilizce kısaltmaları (contractions), öznellik sinyallerini
(zamirler, bağlantı/bahsetme belirteçleri, ünlem/soru ve büyük harf vurgusu)
ve olumsuzluk yapılarını koruyan sınıfı içerir.
"""

from typing import List, Set
import re
import emoji


class TextPreprocessor:
    """
    Twitter paylaşımları için öznellik ve duygu sinyallerini koruyan ön işleme sınıfı.
    """

    CONTRACTIONS: dict[str, str] = {
        "can't": "can not",
        "cannot": "can not",
        "won't": "will not",
        "shan't": "shall not",
        "ain't": "is not",
        "let's": "let us",
    }

    EMOTICON_MAP: dict[str, str] = {
        ":)": " happy ",
        ":-)": " happy ",
        ":D": " laugh ",
        ":-D": " laugh ",
        ":(": " sad ",
        ":-(": " sad ",
        ";)": " wink ",
        ";-)": " wink ",
        ":/": " skeptical ",
        ":-/": " skeptical ",
        ":P": " playful ",
        ":-P": " playful ",
        "<3": " love ",
        ":'(": " crying ",
    }

    # Yalnızca duygu ve öznellik taşımayan saf belirteç/edatları filtrele;
    # zamirler (i, my, me, we, you) Nötr haber ile kişisel görüşü ayırdığı için korunur.
    PURE_STOPWORDS: Set[str] = {
        "a", "an", "the", "of", "at", "by", "from", "into",
        "through", "during", "between", "further",
    }

    def __init__(self) -> None:
        """Minimal stopword kümesini hazırlar."""
        self.stop_words: Set[str] = self.PURE_STOPWORDS

    def clean_text(self, text: str) -> str:
        """
        Ham tweet metnini temizler; emojileri, kısaltmaları ve öznellik ipuçlarını korur.

        Args:
            text (str): Temizlenecek ham tweet metni.

        Returns:
            str: Normalize edilmiş ve temizlenmiş metin dizgisi.
        """
        text = str(text).replace("’", "'").replace("`", "'")

        # 1. URL ve @mention sinyallerini Nötr haber ayrımı için doğal İngilizce tokenlara dönüştür
        text = re.sub(r"http\S+|www\.\S+", " link ", text)
        text = re.sub(r"@\w+", " mention ", text)

        # 2. ASCII ifadeleri (emoticons) kelimelere çevir
        for emo, word in self.EMOTICON_MAP.items():
            text = text.replace(emo, word)

        # 3. Unicode emojileri metne dönüştür
        text = emoji.demojize(text, delimiters=(" ", " ")).replace("_", " ")

        # 4. Tamamı büyük harfli (ALL-CAPS) duygu vurgusunu kontrol et
        caps_words = sum(1 for w in text.split() if len(w) >= 3 and w.isalpha() and w.isupper())

        text = text.lower()

        # 5. İngilizce kısaltmaları aç
        for src, dst in self.CONTRACTIONS.items():
            text = re.sub(rf"\b{re.escape(src)}\b", dst, text)
        text = re.sub(r"n't\b", " not", text)
        text = re.sub(r"'re\b", " are", text)
        text = re.sub(r"'ve\b", " have", text)
        text = re.sub(r"'ll\b", " will", text)
        text = re.sub(r"'d\b", " would", text)
        text = re.sub(r"'m\b", " am", text)
        text = re.sub(r"'s\b", " ", text)

        # 6. Ünlem ve soru işaretlerini bağımsız duygu şiddeti tokenı olarak ayır
        text = re.sub(r"!+", " ! ", text)
        text = re.sub(r"\?+", " ? ", text)

        # 7. Ardışık harf uzatmalarını normalize et (sooooo -> soo)
        text = re.sub(r"([a-z])\1{2,}", r"\1\1", text)

        # 8. Hashtag işaretini kaldır, kelimeyi koru
        text = re.sub(r"#", "", text)

        # 9. Harf ve !/? dışındaki karakterleri temizle
        text = re.sub(r"[^a-z!?\s]", " ", text)

        if caps_words >= 2:
            text = text + " emphasis"

        tokens = [
            w for w in text.split()
            if w not in self.stop_words and (len(w) > 1 or w in {"i", "!", "?"})
        ]
        return " ".join(tokens)

    def tokenize(self, text: str) -> List[str]:
        """
        Temizlenmiş metni kelime tokenlarına ayırır.

        Args:
            text (str): İşlenecek metin.

        Returns:
            List[str]: Kelime token listesi.
        """
        return self.clean_text(text).split()
