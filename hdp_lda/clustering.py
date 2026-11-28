"""Optional pre-processing: group words that share a root (warrior / warriors / warfare).

Without it, HDP-LDA can split one theme into near-duplicate topics because inflected forms are
different vocabulary entries. Two words are put in the same cluster when WordNet gives them a
shared lemma or a derivational link (with a string-similarity guard), or, for words unknown to
WordNet, when they share a prefix of at least 4 letters.
"""


def _load_wordnet():
    import nltk
    from nltk.corpus import wordnet

    try:
        wordnet.synsets("test")
    except LookupError:
        nltk.download("wordnet", quiet=True)
    return wordnet


def string_similarity(word1, word2):
    """Fraction of aligned positions with the same letter, relative to the longer word."""
    if not word1 or not word2:
        return 0.0
    matches = sum(1 for a, b in zip(word1, word2) if a == b)
    return matches / max(len(word1), len(word2))


class RootClusterer:
    """Clusters a vocabulary by shared root; see the module docstring."""

    def __init__(self, min_cluster_size=2):
        self.min_cluster_size = min_cluster_size
        self.wordnet = _load_wordnet()
        self.clusters = {}

    def share_root(self, word1, word2):
        wn = self.wordnet
        synsets1, synsets2 = wn.synsets(word1), wn.synsets(word2)

        if not synsets1 or not synsets2:
            # Not in WordNet: fall back to a common prefix of 4+ letters
            prefix = 0
            for a, b in zip(word1, word2):
                if a != b:
                    break
                prefix += 1
            if prefix < 4:
                return False
            if word1.endswith("ing") or word2.endswith("ing"):
                return string_similarity(word1, word2) > 0.8
            return True

        lemmas1 = {lemma.name() for synset in synsets1 for lemma in synset.lemmas()}
        lemmas2 = {lemma.name() for synset in synsets2 for lemma in synset.lemmas()}
        if lemmas1 & lemmas2:
            return True

        # Verbs: only very similar spellings with the same first 4 letters
        if any(s.pos() == "v" for s in synsets1) and any(s.pos() == "v" for s in synsets2):
            return string_similarity(word1, word2) > 0.8 and word1[:4] == word2[:4]

        # Derivationally related forms (e.g. noun <-> adjective)
        for lemma_name in lemmas1:
            for lemma in wn.lemmas(lemma_name):
                related = {other.name() for other in lemma.derivationally_related_forms()}
                if related & lemmas2 and string_similarity(word1, word2) > 0.5:
                    return True
        return False

    def cluster(self, words):
        """Greedy clustering in sorted order: each word joins the first cluster whose first word
        shares its root. Returns {representative: [words]} for clusters of min_cluster_size+."""
        clusters = []
        for word in sorted(set(words)):
            for members in clusters:
                if self.share_root(word, members[0]):
                    members.append(word)
                    break
            else:
                clusters.append([word])
        self.clusters = {min(members): members for members in clusters if len(members) >= self.min_cluster_size}
        return self.clusters


def replace_with_representatives(tokenized_documents, clusters):
    """Replace every clustered word by its cluster representative (alphabetically first word)."""
    representative = {word: rep for rep, members in clusters.items() for word in members}
    return [[representative.get(word, word) for word in doc] for doc in tokenized_documents]
