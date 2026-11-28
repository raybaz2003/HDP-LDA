from collections import Counter

import numpy as np
import pytest

from hdp_lda import HDP_LDA, tokenize
from hdp_lda.text import load_documents

# Three themes with disjoint vocabularies: a sampler that works must separate them.
THEMES = [
    "planet orbit star telescope galaxy comet rocket astronaut",
    "piano violin melody concert orchestra guitar rhythm chorus",
    "tomato basil pasta oven flour butter garlic recipe",
]


def synthetic_corpus(docs_per_theme=6, words_per_doc=60, seed=0):
    rng = np.random.default_rng(seed)
    docs, labels = [], []
    for label, theme in enumerate(THEMES):
        words = theme.split()
        for _ in range(docs_per_theme):
            docs.append(list(rng.choice(words, size=words_per_doc)))
            labels.append(label)
    return docs, labels


def train(docs, iterations=40, seed=1, **kwargs):
    params = dict(alpha=1.0, gamma=1.0, eta=0.1)
    params.update(kwargs)
    model = HDP_LDA(max_iter=iterations, seed=seed, verbose=False, **params)
    model.run(model.initialize_vocabulary(docs))
    return model


def test_counts_stay_consistent_with_assignments():
    docs, _ = synthetic_corpus()
    model = train(docs, iterations=5)
    model.check_consistency()
    assert model.topic_word_sums.sum() == sum(map(len, docs))


def test_topics_do_not_mix_themes():
    docs, labels = synthetic_corpus()
    model = train(docs)
    theme_of_word = {word: label for label, theme in enumerate(THEMES) for word in theme.split()}
    for topic in model.active_topics():
        tokens = Counter()
        for word, count in zip(model.vocabulary, model.topic_word_counts[topic]):
            tokens[theme_of_word[word]] += count
        assert max(tokens.values()) / sum(tokens.values()) > 0.95, f"topic {topic} mixes themes: {tokens}"
    assert 3 <= len(model.active_topics()) <= 10
    for d, label in enumerate(labels):
        dominant = model.document_topics(d)[0][0]
        assert set(model.top_words(dominant, 3)) <= set(THEMES[label].split())


def test_sampling_increases_joint_probability_and_removes_topics():
    docs, _ = synthetic_corpus()
    model = train(docs)
    joint = model.metrics["log_joint"]
    topics = model.metrics["num_topics"]
    assert len(joint) == model.max_iter
    assert np.mean(joint[-5:]) > joint[0] + 1000
    assert topics[-1] < topics[0]


def test_same_seed_same_result():
    docs, _ = synthetic_corpus()
    first, second = train(docs, iterations=10, seed=7), train(docs, iterations=10, seed=7)
    assert first.word_topic_assignments == second.word_topic_assignments


def test_merging_keeps_every_word_and_contiguous_ids():
    docs, _ = synthetic_corpus()
    model = train(docs, iterations=3)          # short run: many small, similar topics
    before, after = model.merge_similar_topics(similarity_threshold=0.5)
    assert after < before
    model.check_consistency()
    assert model.topic_word_sums.sum() == sum(map(len, docs))
    used = {k for topics in model.word_topic_assignments for k in topics}
    assert used == set(range(model.num_topics))


def test_compact_topics_and_top_words():
    docs, _ = synthetic_corpus()
    model = train(docs, iterations=10)
    sizes = sorted((model.topic_word_sums[k] for k in model.active_topics()), reverse=True)
    model.compact_topics()
    model.check_consistency()
    assert model.active_topics() == list(range(model.num_topics))
    assert list(model.topic_word_sums) == sizes
    for k in model.active_topics():
        assert all(model.topic_word_counts[k, model.word_to_index[w]] > 0 for w in model.top_words(k, 50))


def test_update_callback_called_every_iteration():
    docs, _ = synthetic_corpus(docs_per_theme=2)
    calls = []
    model = HDP_LDA(alpha=1, gamma=1, eta=0.1, max_iter=4, seed=0, verbose=False)
    model.run(model.initialize_vocabulary(docs), update_callback=lambda it, twc, dtc, D, n: calls.append((it, twc.shape[1], D, n)))
    assert calls == [(i, model.W, len(docs), 4) for i in range(4)]


def test_empty_vocabulary_is_rejected():
    model = HDP_LDA(alpha=1, gamma=1, eta=1, verbose=False)
    model.initialize_vocabulary([[]])
    with pytest.raises(ValueError):
        model.run([[]])


def test_text_helpers(tmp_path):
    path = tmp_path / "docs.txt"
    path.write_text("### DOCUMENT 0\nThe Moon orbits Earth, 384,400 km away.\n### DOCUMENT 1\nA second one.\n")
    docs = load_documents(path)
    assert len(docs) == 2
    assert tokenize(docs[0], {"the"}) == ["moon", "orbits", "earth", "km", "away"]
    assert tokenize("It wasn't easy—mentally, or physically.", {"it", "or"}) == ["wasnt", "easy", "mentally", "physically"]
