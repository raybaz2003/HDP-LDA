"""Command-line interface: python -m hdp_lda [options]"""

import argparse
import sys

from .model import HDP_LDA
from .text import load_documents, load_stopwords, tokenize


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m hdp_lda",
        description="Discover topics in a document collection with HDP-LDA (Gibbs sampling).")
    parser.add_argument("--file", default="data/doc.txt",
                        help="documents, each introduced by a line '### DOCUMENT <n>' (default: %(default)s)")
    parser.add_argument("--iterations", type=int, default=50, help="Gibbs sampling sweeps (default: %(default)s)")
    parser.add_argument("--alpha", type=float, default=1.0, help="document concentration: new tables (default: %(default)s)")
    parser.add_argument("--gamma", type=float, default=1.0, help="top-level concentration: new topics (default: %(default)s)")
    parser.add_argument("--eta", type=float, default=1.0, help="Dirichlet prior on topic-word distributions (default: %(default)s)")
    parser.add_argument("--seed", type=int, default=None, help="random seed for a reproducible run")
    parser.add_argument("--cluster-roots", action="store_true",
                        help="pre-processing: merge words sharing a root (WordNet) before training")
    parser.add_argument("--merge-threshold", type=float, default=None, metavar="T",
                        help="post-processing: merge topics whose cosine similarity is above T (0-1)")
    parser.add_argument("--top-words", type=int, default=10, help="words shown per topic (default: %(default)s)")
    args = parser.parse_args(argv)
    if args.merge_threshold is not None and not 0.0 <= args.merge_threshold <= 1.0:
        parser.error("--merge-threshold must be between 0 and 1")
    return args


def main(argv=None):
    args = parse_args(argv)
    try:
        raw_documents = load_documents(args.file)
    except FileNotFoundError:
        sys.exit(f"Document file not found: {args.file}")

    stop_words = load_stopwords()
    tokenized = [tokens for tokens in (tokenize(doc, stop_words) for doc in raw_documents) if tokens]
    if not tokenized:
        sys.exit("No words left after pre-processing.")

    if args.cluster_roots:
        from .clustering import RootClusterer, replace_with_representatives

        clusters = RootClusterer().cluster(word for doc in tokenized for word in doc)
        print(f"Root clustering: {len(clusters)} clusters, e.g.")
        for rep, members in list(clusters.items())[:5]:
            print(f"  {rep}: {', '.join(members)}")
        tokenized = replace_with_representatives(tokenized, clusters)

    model = HDP_LDA(alpha=args.alpha, gamma=args.gamma, eta=args.eta, max_iter=args.iterations, seed=args.seed)
    documents = model.initialize_vocabulary(tokenized)
    print(f"Training on {len(documents)} documents, {model.W} distinct words, {sum(map(len, documents))} tokens")
    model.run(documents,
              apply_merging=args.merge_threshold is not None,
              similarity_threshold=args.merge_threshold if args.merge_threshold is not None else 0.75)

    print(f"\n{len(model.active_topics())} topics")
    for topic in model.active_topics():
        print(f"Topic {topic:3d} ({model.topic_word_sums[topic]:4d} words): {' '.join(model.top_words(topic, args.top_words))}")

    print("\nMain topics per document")
    for d in range(model.D):
        parts = [f"T{topic} {share:.0%}" for topic, share in model.document_topics(d)[:3]]
        print(f"Document {d}: {', '.join(parts)}")


if __name__ == "__main__":
    main()
