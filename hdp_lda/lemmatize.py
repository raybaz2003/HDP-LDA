"""Optional pre-processing: reduce inflected forms to their WordNet lemma (battles -> battle,
grew -> grow), so the model does not treat them as unrelated words."""

_POS_ORDER = ("n", "v", "a", "r")  # noun first, then verb, adjective, adverb


def _load_wordnet():
    import nltk
    from nltk.corpus import wordnet

    try:
        wordnet.morphy("tests")
    except LookupError:
        nltk.download("wordnet", quiet=True)
    return wordnet


def make_lemmatizer():
    """Return a function word -> lemma (the word itself when WordNet does not know it)."""
    wordnet = _load_wordnet()
    cache = {}

    def lemma(word):
        if word not in cache:
            cache[word] = next((base for pos in _POS_ORDER if (base := wordnet.morphy(word, pos))), word)
        return cache[word]

    return lemma


def lemmatize_documents(tokenized_documents):
    lemma = make_lemmatizer()
    return [[lemma(word) for word in doc] for doc in tokenized_documents]
