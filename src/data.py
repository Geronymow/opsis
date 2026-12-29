"""Data: downloads the books, cleans them and turns text into numbers.

The tokenizer is the simplest one possible: each character becomes a number.
"""

import unicodedata
import urllib.request
from collections import Counter
from pathlib import Path

import torch

BOOKS = {54829: "Brás Cubas", 55682: "Quincas Borba", 55752: "Dom Casmurro"}
URL = "https://www.gutenberg.org/cache/epub/{0}/pg{0}.txt"


def download_book(number, folder):
    """Downloads once and strips the Project Gutenberg header and license."""
    file = Path(folder) / f"{number}.txt"
    if not file.exists():
        with urllib.request.urlopen(URL.format(number), timeout=60) as response:
            raw = response.read().decode("utf-8-sig").replace("\r\n", "\n")
        start = raw.index("\n", raw.index("*** START OF"))
        end = raw.index("*** END OF")
        file.write_text(raw[start:end].strip(), encoding="utf-8")
    return unicodedata.normalize("NFC", file.read_text(encoding="utf-8"))


class Tokenizer:
    def __init__(self, chars):
        self.chars = chars
        self.to_id = {c: i for i, c in enumerate(chars)}

    @classmethod
    def build(cls, text, min_count=20):
        # Very rare characters would only take up vocabulary: they cannot be learned.
        counts = Counter(text)
        return cls("".join(sorted(c for c, n in counts.items() if n >= min_count)))

    def __len__(self):
        return len(self.chars)

    def encode(self, text):
        return [self.to_id[c] for c in text if c in self.to_id]

    def decode(self, ids):
        return "".join(self.chars[i] for i in ids)


def load(folder):
    """Returns (tokenizer, train, validation).

    The last 10% of each book is kept out of training. That is where we measure
    whether the model learned the language or just memorized what it saw.
    """
    Path(folder).mkdir(parents=True, exist_ok=True)
    texts = [download_book(n, folder) for n in BOOKS]
    tok = Tokenizer.build("".join(texts))
    train, validation = [], []
    for text in texts:
        ids = tok.encode(text)
        cut = int(len(ids) * 0.9)
        train += ids[:cut]
        validation += ids[cut:]
    return tok, torch.tensor(train), torch.tensor(validation)


def sample_batch(ids, batch_size, context):
    """x are chunks of text; y are the same chunks, one character ahead."""
    starts = torch.randint(len(ids) - context, (batch_size,)).tolist()
    x = torch.stack([ids[i : i + context] for i in starts])
    y = torch.stack([ids[i + 1 : i + context + 1] for i in starts])
    return x, y
