"""
Metin Ön İşleme (Preprocessing) Modülü.

Sosyal medya paylaşımlarındaki gürültüyü ayıklarken; emojileri (demojize),
ASCII ifadeleri ve olumsuzluk bildiren ekleri (negation) koruyan sınıfı içerir.
"""

from typing import List, Set
import re
import nltk
from nltk.corpus import stopwords
import emoji


class TextPreprocessor:
    """
    Twitter paylaşımları için özelleştirilmiş metin ön işleme sınıfı.
    """

    # Duyguyu tersine çeviren kelimeler (stopword listesinden muaf tutulur)
    NEGATION_WORDS: Set[str] = {
        "no", "nor", "not", "never",
        "don", "don't", "ain", "aren", "aren't", "couldn", "couldn't",
        "didn", "didn't", "doesn", "doesn't", "hadn", "hadn't",
        "hasn", "hasn't", "haven", "haven't", "isn", "isn't",
        "mightn", "mightn't", "mustn", "mustn't", "needn", "needn't",
        "shan", "shan't", "shouldn", "shouldn't", "wasn", "wasn't",
        "weren", "weren't", "won", "won't", "wouldn", "wouldn't",
    }

    # Sosyal medyada yaygın kullanılan ASCII ifadelerin duygu karşılıkları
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

    # Çevrimdışı veya ağ kısıtlı ortamlarda NLTK yedeği
    DEFAULT_ENGLISH_STOPS: Set[str] = {
        "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your", "yours",
        "yourself", "yourselves", "he", "him", "his", "himself", "she", "her", "hers",
        "herself", "it", "its", "itself", "they", "them", "their", "theirs", "themselves",
        "what", "which", "who", "whom", "this", "that", "these", "those", "am", "is", "are",
        "was", "were", "be", "been", "being", "have", "has", "had", "having", "do", "does",
        "did", "doing", "a", "an", "the", "and", "but", "if", "or", "because", "as", "until",
        "while", "of", "at", "by", "for", "with", "about", "against", "between", "into",
        "through", "during", "before", "after", "above", "below", "to", "from", "up", "down",
        "in", "out", "on", "off", "over", "under", "again", "further", "then", "once", "here",
        "there", "when", "where", "why", "how", "all", "any", "both", "each", "few", "more",
        "most", "other", "some", "such", "only", "own", "same", "so", "than", "too", "very",
        "s", "t", "can", "will", "just", "should", "now",
    }

    def __init__(self) -> None:
        """Stopwords havuzunu yükler ve olumsuzluk kelimelerini muaf tutar."""
        try:
            base_stops = set(stopwords.words("english"))
        except Exception:
            try:
                nltk.download("stopwords", quiet=True)
                base_stops = set(stopwords.words("english"))
            except Exception:
                base_stops = self.DEFAULT_ENGLISH_STOPS

        self.stop_words: Set[str] = base_stops - self.NEGATION_WORDS

    def clean_text(self, text: str) -> str:
        """
        Ham tweet metnini temizler, emojileri ve negasyonları korur.

        Args:
            text (str): Temizlenecek ham tweet metni.

        Returns:
            str: Normalize edilmiş ve temizlenmiş metin dizgisi.
        """
        text = str(text)

        # 1. URL ve kullanıcı bahsetmelerini (@mention) kaldır
        text = re.sub(r"http\S+|www\.\S+", " ", text)
        text = re.sub(r"@\w+", " ", text)

        # 2. ASCII İfadeleri (Emoticons) kelimelere çevir
        for emo, word in self.EMOTICON_MAP.items():
            text = text.replace(emo, word)

        # 3. Unicode Emojileri metne dönüştür (örn: 😡 -> :enraged_face: -> enraged face)
        text = emoji.demojize(text, delimiters=(" ", " "))
        text = text.replace("_", " ")

        text = text.lower()

        # 4. Ardışık harf uzatmalarını normalize et (örn: sooooo goooood -> soo good)
        text = re.sub(r"(.)\1{2,}", r"\1\1", text)

        # 5. Hashtag işaretini kaldır, etiketi koru (#happy -> happy)
        text = re.sub(r"#", "", text)

        # 6. Harf ve kesme işareti dışındaki karakterleri temizle
        text = re.sub(r"[^a-z'\s]", " ", text)
        text = re.sub(r"\s+'\s*|\s*'\s+", " ", text)

        # 7. Stopword filtreleme ve kısa token temizliği
        tokens = [w for w in text.split() if w not in self.stop_words and len(w) > 1]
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
