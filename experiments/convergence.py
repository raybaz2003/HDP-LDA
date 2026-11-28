"""Convergence of the sampler on data/doc.txt: joint log probability and number of topics per
iteration, for several random seeds.

    python -m experiments.convergence                 # run, write res/convergence.csv and .png
    python -m experiments.convergence --plot-only     # redraw the figure from the CSV
"""

import argparse
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from hdp_lda import HDP_LDA, load_documents, load_stopwords, tokenize  # noqa: E402

FIELDS = ["seed", "iteration", "log_joint", "num_topics", "num_tables"]


def run(args):
    stop_words = load_stopwords()
    docs = [tokens for tokens in (tokenize(d, stop_words) for d in load_documents(args.file)) if tokens]
    rows = []
    for seed in range(args.seeds):
        model = HDP_LDA(alpha=args.alpha, gamma=args.gamma, eta=args.eta, max_iter=args.iterations,
                        seed=seed, verbose=False)
        model.run(model.initialize_vocabulary(docs))
        for i in range(args.iterations):
            rows.append({"seed": seed, "iteration": i + 1,
                         "log_joint": round(model.metrics["log_joint"][i], 2),
                         "num_topics": model.metrics["num_topics"][i],
                         "num_tables": model.metrics["num_tables"][i]})
        print(f"seed {seed}: {model.metrics['num_topics'][0]} -> {model.metrics['num_topics'][-1]} topics")
    with open(args.csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def plot(args):
    with open(args.csv) as f:
        rows = list(csv.DictReader(f))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    for seed in sorted({r["seed"] for r in rows}, key=int):
        series = [r for r in rows if r["seed"] == seed]
        iterations = [int(r["iteration"]) for r in series]
        ax1.plot(iterations, [float(r["log_joint"]) for r in series], lw=1.2, label=f"seed {seed}")
        ax2.plot(iterations, [int(r["num_topics"]) for r in series], lw=1.2, label=f"seed {seed}")
    ax1.set(title="Joint log probability log p(w, t, k)", xlabel="Iteration", ylabel="log probability")
    ax2.set(title="Active topics", xlabel="Iteration", ylabel="Topics")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(args.png, dpi=120)
    print(f"Saved {args.png}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--file", default="data/doc.txt")
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--eta", type=float, default=1.0)
    parser.add_argument("--csv", default="res/convergence.csv")
    parser.add_argument("--png", default="res/convergence.png")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    if not args.plot_only:
        run(args)
    plot(args)


if __name__ == "__main__":
    main()
