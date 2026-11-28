# HDP-LDA — topic modelling from scratch in Python

[![CI](https://github.com/raybaz2003/HDP-LDA/actions/workflows/ci.yml/badge.svg)](https://github.com/raybaz2003/HDP-LDA/actions/workflows/ci.yml)

A from-scratch implementation of **HDP-LDA** (Hierarchical Dirichlet Process – Latent Dirichlet
Allocation), a topic model that discovers the themes of a document collection **without being told
how many themes there are**. It includes a Gibbs sampler written with NumPy, a command-line tool,
a Tkinter GUI that shows the topics forming live, experiments on convergence and on the α
hyperparameter, and a comparison with Gensim.

> **My role** (team project, *Techniques of Artificial Intelligence* course, Université libre de
> Bruxelles): I built the text preprocessing on my own (tokenization, stop-word filtering, grouping
> related word forms with WordNet) and wrote the Gibbs sampler together with a teammate.
>
> An AI assistant was used only afterwards, in November 2026, to translate the project to English,
> document it, add tests and CI, and fix a few bugs.

**Stack:** Python 3 · NumPy · SciPy · NLTK · Matplotlib · Tkinter · pytest · GitHub Actions · Gensim (baseline only)

![Topics evolving during sampling](res/hdp_lda_topic_evolution.gif)

*Live topic view (recorded with an earlier version of the GUI): each circle is a topic, its size the
share of words it holds.*

---

## What is HDP-LDA?

Classic **LDA** represents each document as a mix of topics and each topic as a distribution over
words, but the number of topics *K* must be chosen in advance. **HDP-LDA** puts a Hierarchical
Dirichlet Process prior on the topics, so the model creates topics when the data needs them and
drops topics that are no longer used.

The model is easiest to picture as the **Chinese Restaurant Franchise**:

- each **document** is a restaurant and each **word** a customer;
- a customer joins an existing **table** with probability proportional to the number of people
  already there, or opens a new table with weight **α**;
- each table serves one **dish** — a **topic** — shared across all restaurants; a new table picks
  an existing dish in proportion to how many tables already serve it, or a brand-new dish with weight **γ**;
- **η** is the symmetric Dirichlet prior on each topic's word distribution.

A detailed explanation with the equations is in
[`Documentation/HDP-LDA/hdp_lda_detailed_summary.md`](Documentation/HDP-LDA/hdp_lda_detailed_summary.md).

## Implementation

[`hdp_lda/model.py`](hdp_lda/model.py) implements posterior sampling in the Chinese Restaurant
Franchise (Teh et al., 2006, §5.1), with the topic–word distributions integrated out:

- **Word step.** Each word leaves its table (an emptied table is removed), then joins table *t*
  with probability ∝ *n<sub>dt</sub> f<sub>k</sub>(w)*, or a new table with probability
  ∝ α · p(w | new table); a new table then picks topic *k* ∝ *m<sub>k</sub> f<sub>k</sub>(w)* or a
  new topic ∝ γ/W.
- **Table step.** Each table is then moved as a whole to topic *k* ∝ *m<sub>k</sub> f<sub>k</sub>(words at the table)*
  or to a new topic ∝ γ f<sub>new</sub>(words at the table). Moving all the words of a table at once lets two topics that hold the same
  theme merge, which word-by-word moves do very slowly.
- **Bookkeeping.** Topic–word counts, topic sizes and tables per topic are cached and updated
  incrementally; `check_consistency()` recomputes them from the assignments (used by the tests).
- **Diagnostics.** After every sweep the model records the joint log probability
  log p(w, t, k) — the density the sampler targets — the number of active topics and the number of tables.
- **Optional pre- and post-processing.** WordNet lemmatization (`battles → battle`, `grew → grow`)
  and merging of topics whose word-count vectors have a cosine similarity above a threshold.

## Results

All figures come from [`experiments/`](experiments) on the example corpus
[`data/doc.txt`](data/doc.txt) (14 short articles, 965 words after stop-word removal), with
γ = η = 1 and α = 1 unless varied. CI re-runs them on every push and attaches the figures to the run.

| Convergence (3 seeds) | Effect of α (3 seeds per value) |
|---|---|
| ![Convergence](res/convergence.png) | ![Alpha sensitivity](res/alpha_sensitivity.png) |

- **Convergence.** About 60 topics remain after the first sweep; within about 10 sweeps the
  number of topics drops to the low teens, then fluctuates around 12 (between 8 and 18). The joint
  log probability rises from about −8,900 to a plateau between −7,000 and −7,300, where it
  fluctuates as expected from a sampler.
- **α.** α controls how many tables a document opens: about 1 per document for α ≤ 0.03 (each
  document essentially gets a single topic), 3.9 for α = 1 and 19 for α = 10. The number of topics
  grows more slowly, from about 10 to 16.5.

Topics found with `python -m hdp_lda --iterations 100 --seed 0` (5 largest of 13, CI run):

```
Topic   0 ( 295 words): vietnam war communist north conflict vietnamese american military communism forces
Topic   1 ( 116 words): play breaking conflict kids often procrastination self skills tasks term
Topic   2 (  81 words): action letting like temperatures accuracy activities already also atmosphere believe
Topic   3 (  77 words): food street accessibility balance bangkok becomes beyond carts celebration childhood
Topic   4 (  77 words): home one time adults another awe became break breathe centers
```

On a corpus this small most words occur once, so beyond the first few words a topic's list is
mostly ties; the themes (the Vietnam war, street food, AI, coffee, cybersecurity, a Mars mission,
climate) are still recovered.

## Repository structure

```
hdp_lda/
├── model.py          # HDP_LDA: Gibbs sampler, diagnostics, topic merging
├── text.py           # Loading "### DOCUMENT n" files, tokenization, NLTK stop words
├── lemmatize.py      # Optional WordNet lemmatization
├── cli.py            # Command line (python -m hdp_lda)
└── gui/              # Tkinter app with live topic plots (python -m hdp_lda.gui)
experiments/
├── convergence.py        # res/convergence.csv and .png
├── alpha_sensitivity.py  # res/alpha_sensitivity.csv and .png
└── gensim_baseline.py    # Gensim's HdpModel on the same documents
tests/test_model.py   # pytest suite
data/                 # Example corpora (doc.txt is the default input)
res/                  # Figures and their CSV data
Documentation/        # Theory notes (HDP-LDA, Gensim) and references
```

## Installation

Requires **Python 3.10+**. Tkinter is needed for the GUI only (Debian/Ubuntu: `sudo apt install python3-tk`).

```bash
git clone https://github.com/raybaz2003/HDP-LDA.git
cd HDP-LDA
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m nltk.downloader stopwords wordnet
```

## How to run

Run every command from the repository root.

```bash
# Command line: train on data/doc.txt and print the topics and each document's main topics
python -m hdp_lda --iterations 100 --seed 0

# Other corpus, hyperparameters, pre- and post-processing
python -m hdp_lda --file data/doc_pre.txt --alpha 0.5 --gamma 1 --eta 0.1 --lemmatize --merge-threshold 0.5

# GUI: load a .txt file, set alpha / gamma / eta and the number of iterations, watch the topics form
python -m hdp_lda.gui

# Experiments (write res/*.csv and res/*.png)
python -m experiments.convergence
python -m experiments.alpha_sensitivity
pip install -r requirements-dev.txt && python -m experiments.gensim_baseline
```

`python -m hdp_lda --help` lists every option. As a library:

```python
from hdp_lda import HDP_LDA, load_documents, load_stopwords, tokenize

stop_words = load_stopwords()
docs = [tokenize(text, stop_words) for text in load_documents("data/doc.txt")]
model = HDP_LDA(alpha=1.0, gamma=1.0, eta=1.0, max_iter=100, seed=0)
model.run(model.initialize_vocabulary(docs))
for topic in model.active_topics():
    print(topic, model.top_words(topic, 8))
```

### Using your own documents

Put your texts in a `.txt` file, each one preceded by a header line `### DOCUMENT <number>`:

```
### DOCUMENT 0
The first document about cats and dogs...
### DOCUMENT 1
Another document about programming and AI...
```

## Tests

```bash
pip install pytest && python -m pytest
```

The tests train on a synthetic corpus with three themes that use disjoint vocabularies and check
that no topic mixes two themes, that the cached counts always match the assignments, that the joint
log probability increases and the number of topics decreases, that a seed makes runs reproducible,
and that topic merging keeps every word. GitHub Actions runs them on every push, runs the command
line with and without the optional steps, and regenerates the figures.

## Limitations

- Pure Python/NumPy: about 3 seconds for 100 sweeps of the example corpus, fine for thousands of words,
  slow for large corpora (Gensim's online variational inference scales much better).
- α, γ and η are fixed by the user; the sampler does not resample them.
- The tokenizer is simple (letters only, English stop words).
