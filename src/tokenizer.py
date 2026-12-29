"""The simplest tokenizer possible: each character becomes a number."""


class Tokenizer:
    def __init__(self, chars):
        self.chars = chars
        self.to_id = {c: i for i, c in enumerate(chars)}

    def __len__(self):
        return len(self.chars)

    def encode(self, text):
        return [self.to_id[c] for c in text if c in self.to_id]

    def decode(self, ids):
        return "".join(self.chars[i] for i in ids)
