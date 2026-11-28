import re
import nltk
from nltk.corpus import stopwords


class TextPreprocessor:
    # Duyguyu tersine çeviren kelimeleri kesinlikle silmiyoruz
    NEGATION_WORDS = {
        "no", "nor", "not", "never",
        "don", "don't", "ain", "aren", "aren't", "couldn", "couldn't",
        "didn", "didn't", "doesn", "doesn't", "hadn", "hadn't",
        "hasn", "hasn't", "haven", "haven't", "isn", "isn't",
        "mightn", "mightn't", "mustn", "mustn't", "needn", "needn't",
        "shan", "shan't", "shouldn", "shouldn't", "wasn", "wasn't",
        "weren", "weren't", "won", "won't", "wouldn", "wouldn't",
    }

    def __init__(self):
        try:
            base_stops = set(stopwords.words("english"))
        except LookupError:
            nltk.download("stopwords", quiet=True)
            base_stops = set(stopwords.words("english"))

        self.stop_words = base_stops - self.NEGATION_WORDS

    def clean_text(self, text: str) -> str:
        text = str(text).lower()
        text = re.sub(r"http\S+|www\.\S+", " ", text)   # Linkleri kaldır
        text = re.sub(r"@\w+", " ", text)               # @user mentionlarını kaldır
        text = re.sub(r"#", "", text)                   # #happy -> happy (anlamı koru)
        text = re.sub(r"[^a-z'\s]", " ", text)          # Harf ve kesme işareti dışını sil
        text = re.sub(r"\s+'\s*|\s*'\s+", " ", text)    # Tek başına kalan kesmeleri temizle

        tokens = [w for w in text.split() if w not in self.stop_words and len(w) > 1]
        return " ".join(tokens)

    def tokenize(self, text: str) -> list[str]:
        return self.clean_text(text).split()