"""Builds the English text Opsis reads before it learns its task (pre-training).

Both sources have open licenses:
- Kubernetes documentation, CC BY 4.0: https://github.com/kubernetes/website
- Simple English Wikipedia, CC BY-SA 4.0: https://huggingface.co/datasets/wikimedia/wikipedia

The text is written the way requests are: lowercase, only letters, digits, apostrophes and
hyphens, one paragraph per line. It stays on the server; it is not part of the repository.

Usage: python corpus.py <folder with the docs in markdown> <output folder>
"""

import random
import re
import sys
import urllib.request
from pathlib import Path

from commands import normalize

WIKIPEDIA = "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.simple/train-00000-of-00001.parquet"
DOCS_CHARS = 6_000_000
WIKI_CHARS = 14_000_000
MIN_WORDS = 6   # shorter lines are headings, menus and list fragments


def paragraphs(text):
    """Blank lines separate paragraphs; lines wrapped inside one are joined."""
    for block in re.split(r"\n\s*\n", text):
        line = normalize(" ".join(block.split("\n")))
        if len(line.split()) >= MIN_WORDS:
            yield line


def docs_text(markdown):
    """Only the prose of a documentation page."""
    markdown = re.sub(r"\A---\n.*?\n---\n", "", markdown, flags=re.S)   # front matter
    markdown = re.sub(r"```.*?```", "", markdown, flags=re.S)             # code blocks
    markdown = re.sub(r"\{\{[<%].*?[%>]\}\}", "", markdown, flags=re.S)   # Hugo shortcodes
    markdown = re.sub(r"<[^>]+>", "", markdown)                           # HTML tags
    markdown = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", markdown)        # links keep their text
    return re.sub(r"https?://\S+", "", markdown)


def collect(texts, limit):
    found, size = [], 0
    for text in texts:
        for line in paragraphs(text):
            found.append(line)
            size += len(line) + 1
            if size >= limit:
                return found
    return found


def wikipedia(path):
    import pyarrow.parquet as pq
    for batch in pq.ParquetFile(path).iter_batches(batch_size=256, columns=["text"]):
        yield from batch.column(0).to_pylist()


def main(docs, out):
    out.mkdir(parents=True, exist_ok=True)
    pages = sorted(docs.rglob("*.md"))
    lines = collect((docs_text(p.read_text(errors="ignore")) for p in pages), DOCS_CHARS)
    print(f"kubernetes docs: {len(pages)} pages, {sum(map(len, lines)):,} characters", flush=True)
    parquet = Path("/tmp/simple-wikipedia.parquet")
    if not parquet.exists():
        urllib.request.urlretrieve(WIKIPEDIA, parquet)
    wiki = collect(wikipedia(parquet), WIKI_CHARS)
    print(f"simple wikipedia: {sum(map(len, wiki)):,} characters", flush=True)
    lines += wiki
    rng = random.Random(0)
    rng.shuffle(lines)
    aside = len(lines) // 100   # 1% is never read: it measures understanding, not memory
    (out / "validation.txt").write_text("\n".join(lines[:aside]) + "\n")
    (out / "train.txt").write_text("\n".join(lines[aside:]) + "\n")
    (out / "SOURCES.txt").write_text(__doc__)
    print(f"written: {sum(map(len, lines[aside:])):,} to read, {sum(map(len, lines[:aside])):,} kept aside")
    for line in lines[:3]:
        print("  example:", line[:150])


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
