"""Effect of alpha (document-level concentration) on data/doc.txt: tables per document and number
of topics at the end of sampling (mean of the last iterations), for several seeds.

    python -m experiments.alpha_sensitivity               # run, write res/alpha_sensitivity.csv and .png
    python -m experiments.alpha_sensitivity --plot-only   # redraw the figure from the CSV
"""

import argparse
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from hdp_lda import HDP_LDA, load_documents, load_stopwords, tokenize  # noqa: E402

FIELDS = ["alpha", "seed", "tables_per_doc", "num_topics", "log_joint"]


def run(args):
    stop_words = load_stopwords()
    docs = [tokens for tokens in (tokenize(d, stop_words) for d in load_documents(args.file)) if tokens]
    rows = []
    last = args.average_last
    for alpha in args.alphas:
        for seed in range(args.seeds):
            model = HDP_LDA(alpha=alpha, gamma=args.gamma, eta=args.eta, max_iter=args.iterations,
                            seed=seed, verbose=False)
            model.run(model.initialize_vocabulary(docs))
            rows.append({"alpha": alpha, "seed": seed,
                         "tables_per_doc": round(np.mean(model.metrics["num_tables"][-last:]) / model.D, 2),
                         "num_topics": round(np.mean(model.metrics["num_topics"][-last:]), 2),
                         "log_joint": round(np.mean(model.metrics["log_joint"][-last:]), 2)})
            print(rows[-1])
    with open(args.csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def plot(args):
    with open(args.csv) as f:
        rows = list(csv.DictReader(f))
    alphas = sorted({float(r["alpha"]) for r in rows})
    # The joint log probability is kept in the CSV but not plotted: it is computed under a
    # different prior for each alpha, so its values are not comparable across alphas.
    panels = [("tables_per_doc", "Tables per document"), ("num_topics", "Active topics")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, (key, title) in zip(axes, panels):
        values = [[float(r[key]) for r in rows if float(r["alpha"]) == a] for a in alphas]
        means = [np.mean(v) for v in values]
        ax.plot(alphas, means, "o-")
        ax.fill_between(alphas, [min(v) for v in values], [max(v) for v in values], alpha=0.2,
                        label="min-max over seeds")
        ax.set(xscale="log", title=title, xlabel="alpha")
        ax.grid(alpha=0.3, which="both")
        ax.legend()
    fig.tight_layout()
    fig.savefig(args.png, dpi=120)
    print(f"Saved {args.png}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--file", default="data/doc.txt")
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.01, 0.03, 0.1, 0.3, 1, 3, 10])
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--eta", type=float, default=1.0)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--average-last", type=int, default=20, help="average the metrics over the last N iterations")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--csv", default="res/alpha_sensitivity.csv")
    parser.add_argument("--png", default="res/alpha_sensitivity.png")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    if not args.plot_only:
        run(args)
    plot(args)


if __name__ == "__main__":
    main()
