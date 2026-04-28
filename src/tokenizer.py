import re
import json
from collections import Counter

class RomanNumberDetector:
    """Detects Roman numerals used as list/heading markers."""
    ROMAN_REGEX = re.compile(
        r"^(?=[MDCLXVI])(M{0,4}"
        r"(CM|CD|D?C{0,3})"
        r"(XC|XL|L?X{0,3})"
        r"(IX|IV|V?I{0,3}))$"
    )

    @classmethod
    def is_roman_numeral(cls, token):
        token = token.strip().upper()
        return bool(cls.ROMAN_REGEX.match(token))


class PunctuationDetector:
    """Separates punctuation from words."""
    @staticmethod
    def split_punctuation(text):
        return re.findall(r"\w+|[^\w\s]", text, re.UNICODE)


class SimpleTokenizer:
    """Main tokenizer with optional Roman numeral & punctuation handling."""
    def __init__(self, lowercase=True, remove_roman=True, separate_punct=True):
        self.lowercase = lowercase
        self.remove_roman = remove_roman
        self.separate_punct = separate_punct
        self.stoi = {}
        self.itos = {}

    def tokenize(self, text):
        if self.separate_punct:
            tokens = PunctuationDetector.split_punctuation(text)
        else:
            tokens = text.split()

        if self.lowercase:
            tokens = [t.lower() for t in tokens]

        if self.remove_roman:
            cleaned_tokens = []
            for i, tok in enumerate(tokens):
                if RomanNumberDetector.is_roman_numeral(tok):
                    if i + 1 < len(tokens) and tokens[i+1] in {".", ")", "-"}:
                        continue
                cleaned_tokens.append(tok)
            tokens = cleaned_tokens

        return tokens

    def build_vocab(self, texts, min_freq=1):
        counter = Counter()
        for text in texts:
            counter.update(self.tokenize(text))

        tokens = [tok for tok, freq in counter.items() if freq >= min_freq]
        self.stoi = {tok: i for i, tok in enumerate(tokens)}
        self.itos = {i: tok for tok, i in self.stoi.items()}

    def encode(self, text):
        return [self.stoi[tok] for tok in self.tokenize(text) if tok in self.stoi]

    def decode(self, ids):
        return " ".join(self.itos[i] for i in ids if i in self.itos)
    @property
    def vocab_size(self):
        return len(self.stoi)

    # ✅ Save tokenizer
    def save(self, filepath):
        data = {
            "lowercase": self.lowercase,
            "remove_roman": self.remove_roman,
            "separate_punct": self.separate_punct,
            "stoi": self.stoi,
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    # ✅ Load tokenizer
    @classmethod
    def load(cls, filepath):
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        tokenizer = cls(
            lowercase=data.get("lowercase", True),
            remove_roman=data.get("remove_roman", True),
            separate_punct=data.get("separate_punct", True),
        )
        tokenizer.stoi = data["stoi"]
        tokenizer.itos = {i: tok for tok, i in tokenizer.stoi.items()}
        return tokenizer
