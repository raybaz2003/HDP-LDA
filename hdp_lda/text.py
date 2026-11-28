"""Loading and tokenising the document collections."""

import re

DOCUMENT_HEADER = re.compile(r"### DOCUMENT \d+\n(.*?)(?=### DOCUMENT \d+|\Z)", re.DOTALL)


def load_documents(path):
    """Read a text file where each document starts with a line ``### DOCUMENT <n>``."""
    with open(path, "r", encoding="utf-8") as file:
        content = file.read()
    return [doc.strip() for doc in DOCUMENT_HEADER.findall(content) if doc.strip()]


def load_stopwords():
    """English stop words from NLTK (downloaded on first use)."""
    import nltk

    try:
        return set(nltk.corpus.stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        return set(nltk.corpus.stopwords.words("english"))


def tokenize(text, stop_words):
    """Keep letters only, lower-case, split on whitespace, drop stop words and 1-letter tokens."""
    text = re.sub(r"[^a-zA-Z\s]", "", text).lower()
    return [token for token in text.split() if token not in stop_words and len(token) > 1]
