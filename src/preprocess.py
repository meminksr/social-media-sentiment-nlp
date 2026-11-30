import re
import nltk
from nltk.corpus import stopwords
import emoji


class TextPreprocessor:
    # Duyguyu tersine çeviren kelimeler (stopword listesinden muaf tutulur)
    NEGATION_WORDS = {
        "no", "nor", "not", "never",
        "don", "don't", "ain", "aren", "aren't", "couldn", "couldn't",
        "didn", "didn't", "doesn", "doesn't", "hadn", "hadn't",
        "hasn", "hasn't", "haven", "haven't", "isn", "isn't",
        "mightn", "mightn't", "mustn", "mustn't", "needn", "needn't",
        "shan", "shan't", "shouldn", "shouldn't", "wasn", "wasn't",
        "weren", "weren't", "won", "won't", "wouldn", "wouldn't",
    }

    # Sosyal medyada yaygın kullanılan ASCII ifadelerin duygu karşılıkları
    EMOTICON_MAP = {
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

    DEFAULT_ENGLISH_STOPS = {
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

    def __init__(self):
        try:
            base_stops = set(stopwords.words("english"))
        except Exception:
            try:
                nltk.download("stopwords", quiet=True)
                base_stops = set(stopwords.words("english"))
            except Exception:
                base_stops = self.DEFAULT_ENGLISH_STOPS

        self.stop_words = base_stops - self.NEGATION_WORDS

    def clean_text(self, text: str) -> str:
        text = str(text)

        #  URL ve kullanıcı bahsetmelerini (@mention) kaldır
        text = re.sub(r"http\S+|www\.\S+", " ", text)
        text = re.sub(r"@\w+", " ", text)

        #  ASCII İfadeleri (Emoticons) kelimelere çevir
        for emo, word in self.EMOTICON_MAP.items():
            text = text.replace(emo, word)

        #  Unicode Emojileri metne dönüştür (örn: 😡 -> :enraged_face: -> enraged face)
        text = emoji.demojize(text, delimiters=(" ", " "))
        text = text.replace("_", " ")

        text = text.lower()

        # Ardışık harf uzatmalarını normalize et (örn: sooooo goooood -> soo good)
        text = re.sub(r"(.)\1{2,}", r"\1\1", text)

        #  Hashtag işaretini kaldır, etiketi koru (#happy -> happy)
        text = re.sub(r"#", "", text)

        # Harf ve kesme işareti dışındaki karakterleri temizle
        text = re.sub(r"[^a-z'\s]", " ", text)
        text = re.sub(r"\s+'\s*|\s*'\s+", " ", text)

        #  Stopword filtreleme ve kısa token temizliği
        tokens = [w for w in text.split() if w not in self.stop_words and len(w) > 1]
        return " ".join(tokens)

    def tokenize(self, text: str) -> list[str]:
        return self.clean_text(text).split()
