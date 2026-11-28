"""HDP-LDA trained with Gibbs sampling in the Chinese Restaurant Franchise representation.

Notation (Teh et al., 2006):
    alpha  concentration of each document's restaurant: weight of opening a new table
    gamma  concentration of the franchise: weight of serving a brand-new dish (topic)
    eta    symmetric Dirichlet prior on each topic's word distribution
"""

from collections import Counter

import numpy as np
from scipy.special import gammaln


class HDP_LDA:
    """HDP-LDA topic model.

    Typical use::

        model = HDP_LDA(alpha=1.0, gamma=1.0, eta=1.0, max_iter=50, seed=0)
        docs = model.initialize_vocabulary(tokenized_documents)   # lists of words -> lists of ids
        model.run(docs)
        for k in model.active_topics():
            print(k, model.top_words(k, 10))
    """

    def __init__(self, alpha, gamma, eta, W=0, max_iter=50, seed=None, verbose=True, resample_tables=True):
        self.alpha = alpha
        self.gamma = gamma
        self.eta = eta
        self.W = W                  # vocabulary size, set by initialize_vocabulary()
        self.max_iter = max_iter
        self.verbose = verbose
        self.resample_tables = resample_tables  # also resample each table's topic every sweep
        self.rng = np.random.default_rng(seed)

        self.vocabulary = []
        self.word_to_index = {}
        self.index_to_word = {}

        self.D = 0
        self.documents = []
        self.num_topics = 0         # topic slots (a slot whose topic died is reused)

        # Chinese Restaurant Franchise state
        self.word_table_assignments = []   # [d][n] -> table of word n in document d
        self.word_topic_assignments = []   # [d][n] -> topic of word n in document d
        self.table_topic_assignments = []  # [d][t] -> topic (dish) served at table t
        self.table_counts = []             # [d][t] -> number of words at table t

        # Global counts, kept in sync incrementally
        self.topic_word_counts = np.zeros((0, 0), dtype=int)  # [k, w]
        self.topic_word_sums = np.zeros(0, dtype=int)         # [k] words assigned to topic k
        self.topic_table_counts = np.zeros(0, dtype=int)      # [k] tables serving topic k
        self.total_tables = 0

        self.metrics = {"log_joint": [], "log_likelihood": [], "num_topics": [], "num_tables": []}

    # ------------------------------------------------------------------ vocabulary

    def initialize_vocabulary(self, tokenized_documents, word_to_index=None):
        """Build the vocabulary (sorted, so ids are reproducible) and return documents as word ids."""
        if word_to_index is None:
            words = sorted({word for doc in tokenized_documents for word in doc})
            word_to_index = {word: idx for idx, word in enumerate(words)}
        self.word_to_index = dict(word_to_index)
        self.index_to_word = {idx: word for word, idx in self.word_to_index.items()}
        self.vocabulary = [self.index_to_word[i] for i in range(len(self.index_to_word))]
        self.W = len(self.vocabulary)
        return [[self.word_to_index[w] for w in doc if w in self.word_to_index] for doc in tokenized_documents]

    # ------------------------------------------------------------------ training

    def run(self, documents, apply_merging=False, similarity_threshold=0.75, update_callback=None):
        """Train on documents given as lists of word ids.

        update_callback(iteration, topic_word_counts, doc_topic_counts, num_docs, max_iter) is
        called after every iteration (used by the GUI for live plots).
        """
        if self.W <= 0:
            raise ValueError("Empty vocabulary: call initialize_vocabulary() first")
        self._initialize(documents)
        for iteration in range(self.max_iter):
            for d in range(self.D):
                for n, word in enumerate(self.documents[d]):
                    self._resample_word(d, n, word)
                if self.resample_tables:
                    for t in range(len(self.table_topic_assignments[d])):
                        self._resample_table_topic(d, t)
            self._record_metrics()
            if update_callback is not None:
                doc_topic_counts = [Counter(topics) for topics in self.word_topic_assignments]
                update_callback(iteration, self.topic_word_counts.copy(), doc_topic_counts, self.D, self.max_iter)
            if self.verbose and (iteration % 10 == 0 or iteration == self.max_iter - 1):
                print(f"Iteration {iteration + 1}/{self.max_iter} - active topics: {self.metrics['num_topics'][-1]}"
                      f", log p(w,t,k) = {self.metrics['log_joint'][-1]:.1f}")
        if apply_merging:
            self.merge_similar_topics(similarity_threshold)

    def _initialize(self, documents):
        """Random start: each word joins a uniformly chosen table of its document or opens a new
        one, and every new table gets a brand-new topic (so training starts with many topics)."""
        self.D = len(documents)
        self.documents = [list(doc) for doc in documents]
        self.num_topics = 0
        self.topic_word_counts = np.zeros((0, self.W), dtype=int)
        self.topic_word_sums = np.zeros(0, dtype=int)
        self.topic_table_counts = np.zeros(0, dtype=int)
        self.total_tables = 0
        self.metrics = {"log_joint": [], "log_likelihood": [], "num_topics": [], "num_tables": []}
        self.word_table_assignments, self.word_topic_assignments = [], []
        self.table_topic_assignments, self.table_counts = [], []

        for doc in self.documents:
            word_tables, word_topics, table_topics, table_counts = [], [], [], []
            for word in doc:
                table = int(self.rng.integers(len(table_topics) + 1))
                if table == len(table_topics):
                    topic = self._new_topic()
                    table_topics.append(topic)
                    table_counts.append(0)
                    self.topic_table_counts[topic] += 1
                    self.total_tables += 1
                topic = table_topics[table]
                table_counts[table] += 1
                word_tables.append(table)
                word_topics.append(topic)
                self.topic_word_counts[topic, word] += 1
                self.topic_word_sums[topic] += 1
            self.word_table_assignments.append(word_tables)
            self.word_topic_assignments.append(word_topics)
            self.table_topic_assignments.append(table_topics)
            self.table_counts.append(table_counts)

    def _new_topic(self):
        """Return an empty topic slot: reuse the first unused one, otherwise append a new one."""
        free = np.flatnonzero((self.topic_table_counts == 0) & (self.topic_word_sums == 0))
        if free.size:
            return int(free[0])
        self.topic_word_counts = np.vstack([self.topic_word_counts, np.zeros((1, self.W), dtype=int)])
        self.topic_word_sums = np.append(self.topic_word_sums, 0)
        self.topic_table_counts = np.append(self.topic_table_counts, 0)
        self.num_topics += 1
        return self.num_topics - 1

    def _word_likelihoods(self, word):
        """f_k(w) = (n_kw + eta) / (n_k + W eta) for every topic k."""
        return (self.topic_word_counts[:, word] + self.eta) / (self.topic_word_sums + self.W * self.eta)

    def _sample(self, weights):
        """Index drawn with probability proportional to the (unnormalised) weights."""
        cumulative = np.cumsum(weights)
        return int(np.searchsorted(cumulative, self.rng.random() * cumulative[-1], side="right"))

    def _resample_word(self, d, n, word):
        # 1. Remove the word from its table (and the table if it becomes empty)
        table = self.word_table_assignments[d][n]
        topic = self.table_topic_assignments[d][table]
        self.topic_word_counts[topic, word] -= 1
        self.topic_word_sums[topic] -= 1
        self.table_counts[d][table] -= 1
        if self.table_counts[d][table] == 0:
            self._remove_table(d, table, topic)

        # 2. p(existing table t) ∝ n_dt f_k(w);  p(new table) ∝ alpha * p(w | new table)
        likelihoods = self._word_likelihoods(word)
        prior_likelihood = 1.0 / self.W
        topics_d = np.asarray(self.table_topic_assignments[d], dtype=int)
        existing = np.asarray(self.table_counts[d], dtype=float) * likelihoods[topics_d]
        dish_weights = np.append(self.topic_table_counts * likelihoods, self.gamma * prior_likelihood)
        new_table = self.alpha * dish_weights.sum() / (self.total_tables + self.gamma)
        table = self._sample(np.append(existing, new_table))

        # 3. A new table picks an existing dish (∝ m_k f_k(w)) or a new one (∝ gamma / W)
        if table == len(topics_d):
            topic = self._sample(dish_weights)
            if topic == self.num_topics:
                topic = self._new_topic()
            self.table_topic_assignments[d].append(topic)
            self.table_counts[d].append(0)
            self.topic_table_counts[topic] += 1
            self.total_tables += 1
        topic = self.table_topic_assignments[d][table]

        # 4. Add the word back
        self.table_counts[d][table] += 1
        self.word_table_assignments[d][n] = table
        self.word_topic_assignments[d][n] = topic
        self.topic_word_counts[topic, word] += 1
        self.topic_word_sums[topic] += 1

    def _resample_table_topic(self, d, t):
        """Move a whole table to another topic: p(k) ∝ m_k f_k(words at t), new topic ∝ gamma.

        Moving all the words of a table at once lets two topics that hold the same theme merge,
        which word-by-word moves alone do very slowly (Teh et al., 2006, section 5.1)."""
        old_topic = self.table_topic_assignments[d][t]
        positions = [n for n, table in enumerate(self.word_table_assignments[d]) if table == t]
        counts = Counter(self.documents[d][n] for n in positions)
        words = np.fromiter(counts.keys(), dtype=int)
        word_counts = np.fromiter(counts.values(), dtype=int)
        size = len(positions)

        self.topic_word_counts[old_topic, words] -= word_counts
        self.topic_word_sums[old_topic] -= size
        self.topic_table_counts[old_topic] -= 1

        w_eta = self.W * self.eta
        current = self.topic_word_counts[:, words]
        log_lik = (gammaln(self.topic_word_sums + w_eta) - gammaln(self.topic_word_sums + size + w_eta)
                   + (gammaln(current + word_counts + self.eta) - gammaln(current + self.eta)).sum(axis=1))
        log_new = (gammaln(w_eta) - gammaln(size + w_eta)
                   + (gammaln(word_counts + self.eta) - gammaln(self.eta)).sum())
        with np.errstate(divide="ignore"):
            log_weights = np.append(np.log(self.topic_table_counts) + log_lik, np.log(self.gamma) + log_new)
        topic = self._sample(np.exp(log_weights - log_weights.max()))
        if topic == self.num_topics:
            topic = self._new_topic()

        self.topic_word_counts[topic, words] += word_counts
        self.topic_word_sums[topic] += size
        self.topic_table_counts[topic] += 1
        self.table_topic_assignments[d][t] = topic
        for n in positions:
            self.word_topic_assignments[d][n] = topic

    def _remove_table(self, d, table, topic):
        del self.table_topic_assignments[d][table]
        del self.table_counts[d][table]
        self.topic_table_counts[topic] -= 1
        self.total_tables -= 1
        assignments = self.word_table_assignments[d]
        for i, t in enumerate(assignments):
            if t > table:
                assignments[i] = t - 1

    # ------------------------------------------------------------------ diagnostics

    def log_likelihood(self):
        """log p(w | z): Dirichlet-multinomial marginal likelihood of the words given their topic
        assignments (topic-word distributions integrated out)."""
        active = self.topic_word_sums > 0
        counts = self.topic_word_counts[active]
        sums = self.topic_word_sums[active]
        k = counts.shape[0]
        return float(k * (gammaln(self.W * self.eta) - self.W * gammaln(self.eta))
                     - gammaln(sums + self.W * self.eta).sum()
                     + gammaln(counts + self.eta).sum())

    def log_joint(self):
        """log p(w, t, k): the words' likelihood plus the Chinese Restaurant Franchise prior on the
        seating (tables per document, Ewens formula with alpha) and on the dishes (topics per
        table, with gamma). This is the density the Gibbs sampler targets, so it is the right
        quantity to monitor: it rises during burn-in and then fluctuates around a plateau."""
        log_p = self.log_likelihood()
        for counts in self.table_counts:
            n_d = sum(counts)
            if n_d:
                log_p += (len(counts) * np.log(self.alpha) + gammaln(np.asarray(counts)).sum()
                          + gammaln(self.alpha) - gammaln(self.alpha + n_d))
        m_k = self.topic_table_counts[self.topic_table_counts > 0]
        log_p += (len(m_k) * np.log(self.gamma) + gammaln(m_k).sum()
                  + gammaln(self.gamma) - gammaln(self.gamma + self.total_tables))
        return float(log_p)

    def _record_metrics(self):
        self.metrics["log_joint"].append(self.log_joint())
        self.metrics["log_likelihood"].append(self.log_likelihood())
        self.metrics["num_topics"].append(int(np.sum(self.topic_word_sums > 0)))
        self.metrics["num_tables"].append(int(self.total_tables))

    def check_consistency(self):
        """Raise AssertionError if the cached counts disagree with the assignments (used in tests)."""
        expected = np.zeros_like(self.topic_word_counts)
        tables = np.zeros_like(self.topic_table_counts)
        for d, doc in enumerate(self.documents):
            counts = Counter(self.word_table_assignments[d])
            assert [counts[t] for t in range(len(self.table_counts[d]))] == self.table_counts[d]
            assert all(c > 0 for c in self.table_counts[d]), "empty table kept"
            for n, word in enumerate(doc):
                topic = self.table_topic_assignments[d][self.word_table_assignments[d][n]]
                assert topic == self.word_topic_assignments[d][n]
                expected[topic, word] += 1
            for topic in self.table_topic_assignments[d]:
                tables[topic] += 1
        assert np.array_equal(expected, self.topic_word_counts)
        assert np.array_equal(expected.sum(axis=1), self.topic_word_sums)
        assert np.array_equal(tables, self.topic_table_counts)
        assert tables.sum() == self.total_tables

    # ------------------------------------------------------------------ results

    def active_topics(self):
        """Indices of the topics that currently hold at least one word."""
        return [int(k) for k in np.flatnonzero(self.topic_word_sums > 0)]

    def get_topic_distributions(self):
        """Posterior mean word distribution of every topic slot, shape (num_topics, W)."""
        if self.num_topics == 0:
            return np.zeros((0, self.W))
        return (self.topic_word_counts + self.eta) / (self.topic_word_sums[:, None] + self.W * self.eta)

    def top_words(self, topic, n=10):
        """The n most frequent words of a topic (only words actually assigned to it)."""
        counts = self.topic_word_counts[topic]
        order = np.argsort(-counts, kind="stable")[:n]
        return [self.index_to_word[int(i)] for i in order if counts[i] > 0]

    def compact_topics(self):
        """Renumber the active topics 0..K-1, largest first, and drop the unused slots."""
        order = sorted(self.active_topics(), key=lambda k: -self.topic_word_sums[k])
        new_id = {old: new for new, old in enumerate(order)}
        self.table_topic_assignments = [[new_id[k] for k in tables] for tables in self.table_topic_assignments]
        self.word_topic_assignments = [[new_id[k] for k in topics] for topics in self.word_topic_assignments]
        self.topic_word_counts = self.topic_word_counts[order]
        self.topic_word_sums = self.topic_word_sums[order]
        self.topic_table_counts = self.topic_table_counts[order]
        self.num_topics = len(order)

    def document_topics(self, d):
        """Topic proportions of document d as a list of (topic, proportion), largest first."""
        counts = Counter(self.word_topic_assignments[d])
        total = sum(counts.values())
        return [(topic, count / total) for topic, count in counts.most_common()] if total else []

    # ------------------------------------------------------------------ post-processing

    def merge_similar_topics(self, similarity_threshold=0.75):
        """Merge active topics whose word-count vectors have cosine similarity above the threshold.

        Similar topics are grouped transitively (union-find), every assignment is remapped to its
        group, topic ids are made contiguous, and all counts are rebuilt from the assignments.
        Returns the number of active topics before and after merging.
        """
        active = self.active_topics()
        before = len(active)
        if before < 2:
            return before, before

        # Compare the topics' word counts: the smoothed distributions are dominated by the prior
        # when eta * W is large compared with the counts, which makes every topic look alike.
        counts = self.topic_word_counts[active].astype(float)
        unit = counts / np.linalg.norm(counts, axis=1, keepdims=True)
        similarity = unit @ unit.T

        parent = list(range(before))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for i in range(before):
            for j in range(i + 1, before):
                if similarity[i, j] > similarity_threshold:
                    parent[find(j)] = find(i)

        roots = sorted({find(i) for i in range(before)})
        new_id = {root: idx for idx, root in enumerate(roots)}
        remap = {active[i]: new_id[find(i)] for i in range(before)}

        self.table_topic_assignments = [[remap[k] for k in tables] for tables in self.table_topic_assignments]
        self.word_topic_assignments = [[remap[k] for k in topics] for topics in self.word_topic_assignments]

        self.num_topics = len(roots)
        self.topic_word_counts = np.zeros((self.num_topics, self.W), dtype=int)
        self.topic_table_counts = np.zeros(self.num_topics, dtype=int)
        for d, doc in enumerate(self.documents):
            for word, topic in zip(doc, self.word_topic_assignments[d]):
                self.topic_word_counts[topic, word] += 1
            for topic in self.table_topic_assignments[d]:
                self.topic_table_counts[topic] += 1
        self.topic_word_sums = self.topic_word_counts.sum(axis=1)
        if self.verbose:
            print(f"Merged similar topics (cosine > {similarity_threshold}): {before} -> {self.num_topics}")
        return before, self.num_topics
