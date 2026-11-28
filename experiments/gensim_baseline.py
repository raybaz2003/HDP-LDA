"""Baseline: Gensim's HdpModel (online variational inference) on the same documents.

    python -m experiments.gensim_baseline [--file data/doc.txt] [--seed 0]

Prints the first topics returned by show_topics() and the main topics of each document, to compare
with the output of `python -m hdp_lda`.
"""

import argparse

from gensim.corpora import Dictionary
from gensim.models import HdpModel

from hdp_lda import load_documents, load_stopwords, tokenize


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--file", default="data/doc.txt")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--topics", type=int, default=10, help="number of topics to print")
    args = parser.parse_args()

    stop_words = load_stopwords()
    docs = [tokens for tokens in (tokenize(d, stop_words) for d in load_documents(args.file)) if tokens]
    dictionary = Dictionary(docs)
    corpus = [dictionary.doc2bow(doc) for doc in docs]

    model = HdpModel(corpus=corpus, id2word=dictionary, alpha=1, gamma=1, eta=1, random_state=args.seed)

    print("Topics:")
    for topic_id, words in model.show_topics(num_topics=args.topics, num_words=8, formatted=False):
        print(f"Topic {topic_id:3d}: {' '.join(word for word, _ in words)}")

    print("\nMain topics per document:")
    for d, bow in enumerate(corpus):
        top = sorted(model[bow], key=lambda item: -item[1])[:3]
        print(f"Document {d}: " + ", ".join(f"T{k} {p:.0%}" for k, p in top))


if __name__ == "__main__":
    main()
