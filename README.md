# HDP-LDA — topic modelling from scratch in Python

A from-scratch implementation of **HDP-LDA** (Hierarchical Dirichlet Process – Latent Dirichlet
Allocation), a topic model that discovers the themes in a collection of documents **without being
told in advance how many themes there are**. The project includes a Gibbs sampler, optional
pre- and post-processing to get cleaner topics, a comparison with the Gensim library, a
hyperparameter study, and a Tkinter GUI that animates the topics as the model learns.

> University team project — *Techniques of Artificial Intelligence* course, Université libre de Bruxelles (ULB).

**Languages and libraries:** Python 3 · NumPy · NLTK · Matplotlib · Tkinter · Gensim (baseline only) · scikit-learn

![Topics evolving during sampling](res/hdp_lda_topic_evolution.gif)

---

## What is HDP-LDA?

Classic **LDA** represents each document as a mix of topics and each topic as a distribution over
words, but you must choose the number of topics *K* yourself. **HDP-LDA** removes that choice: it
puts a Hierarchical Dirichlet Process prior on the topics, so the model can create new topics
when the data needs them and drop topics that are no longer used.

The model is easiest to picture as the **Chinese Restaurant Franchise**:

- each **document** is a restaurant, each **word** is a customer;
- a customer sits at an existing **table** (with probability proportional to how many people sit
  there) or opens a new table (controlled by **α**);
- each table serves one **dish** — a **topic** — shared across all restaurants; a new table picks
  an existing dish or a brand-new one (controlled by **γ**);
- **η** is the Dirichlet prior that smooths each topic's word distribution.

Inference uses **Gibbs sampling on the Chinese Restaurant Franchise**: at every iteration, each
word is removed from its table, then reassigned to a table (and possibly a new topic) by sampling
from the conditional probabilities. Tables that become empty are removed along the way.

A detailed explanation with the equations is in
[`Documentation/HDP-LDA/hdp_lda_detailed_summary.md`](Documentation/HDP-LDA/hdp_lda_detailed_summary.md).

## Features

- **HDP-LDA Gibbs sampler written from scratch** with NumPy (`src/HDP_LDA/hdp_lda.py`), with count
  caches to keep each iteration fast.
- **Optional word-clustering pre-processing** (`src/preprocessing/`): groups words that share a
  root (e.g. *warrior / warriors / warfare*) using WordNet and string similarity, so the model does
  not split one theme into several near-duplicate topics.
- **Optional topic merging post-processing**: after sampling, topics whose word distributions are
  too similar (cosine similarity above a threshold, 0.75 by default) are merged.
- **Interactive GUI** (`src/Anim/`): load a document file, tune α, γ and η with sliders, run the
  sampler and watch topics and per-document topic proportions evolve live.
- **Baseline with Gensim** (`src/Gensim/hdp.py`): runs Gensim's `HdpModel` on the same documents
  for comparison.
- **Hyperparameter study** (`src/Hyperparameter/alpha_monitoring.py`): measures how α changes the
  number of tables, the number of topics and the log-likelihood.

## Results

| Hyperparameter study (effect of α) | Convergence of the from-scratch model |
|---|---|
| ![Alpha sensitivity](res/alpha_sensitivity.png) | ![Convergence](res/hdp_lda_convergence.png) |

The sampler starts with well over 100 topics and settles on a much smaller number as iterations
go on, without the number of topics ever being given as input.

## Repository structure

```
src/
├── HDP_LDA/hdp_lda.py              # Command-line version: the full HDP-LDA model and its main()
├── preprocessing/preprocessing.py  # Word clustering by shared root (WordNet + string similarity)
├── Anim/
│   ├── HDPGui.py                   # Tkinter GUI
│   ├── hdp_from_scratch.py         # Model version used by the GUI (records history for animation)
│   └── hdp_animation.py            # Live topic and document plots
├── Gensim/hdp.py                   # Baseline with Gensim's HdpModel
├── Hyperparameter/alpha_monitoring.py  # α sensitivity analysis
└── main_GUI.py                     # Entry point of the GUI
data/
├── doc.txt                         # Example corpus (default input)
├── doc_pre.txt, doc_prof.txt       # Other example corpora
└── Documents_for_HDP-LDA.csv       # Small toy corpus
res/                                # Figures and animation produced by the project
Documentation/                      # Theory notes (HDP-LDA, Gensim) and references
```

## Installation

Requires **Python 3.10–3.12**. Tkinter comes with most Python installations (on Debian/Ubuntu:
`sudo apt install python3-tk`).

```bash
git clone https://github.com/raybaz2003/HDP-LDA.git
cd HDP-LDA
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install numpy matplotlib nltk gensim scikit-learn
python -m nltk.downloader stopwords wordnet
```

## How to run

Run every command **from the repository root**: the scripts read `./data/doc.txt` by default.

### 1. Command-line model

```bash
python src/HDP_LDA/hdp_lda.py
```

The script asks two questions:

1. **Pre-processing:** `1` = basic (lower-casing, punctuation and stop-word removal), `2` = word
   clustering by shared root (labelled "Word2Vec-based" in the menu). With `2`, answer `y` to keep
   the default parameters.
2. **Post-processing:** `1` = keep all topics, `2` = merge similar topics (you can then enter a
   similarity threshold between 0 and 1, default 0.75).

It then runs the Gibbs sampler and prints the top 10 words of every discovered topic, followed by
the topic distribution of each document.

### 2. Interactive GUI

```bash
python src/main_GUI.py
```

Load a `.txt` corpus, adjust α, γ and η, and start the sampler to watch the topics form.

### 3. Gensim baseline

```bash
python src/Gensim/hdp.py
```

Prints the topics found by Gensim and each document's topic distribution, and saves a
topic-coherence plot (`hdp_convergence.png`) in the current folder.

### Using your own documents

Put your texts in a `.txt` file, each one preceded by a header line `### DOCUMENT <number>`:

```
### DOCUMENT 0
The first document about cats and dogs...
### DOCUMENT 1
Another document about programming and AI...
```

Then either replace `data/doc.txt` or open your file from the GUI.

### Note on the α study

`src/Hyperparameter/alpha_monitoring.py` produced `res/alpha_sensitivity.png`. It was written
against an earlier version of the model module, so its imports need updating before it can be
re-run.
