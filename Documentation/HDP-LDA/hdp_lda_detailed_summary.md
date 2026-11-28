# HDP-LDA: A Detailed and Rigorous Explanation (Refined)

## Overview

**Hierarchical Dirichlet Process Latent Dirichlet Allocation (HDP-LDA)** is a nonparametric Bayesian extension of Latent Dirichlet Allocation (LDA). Unlike LDA, it does **not require pre-specifying the number of topics**; instead, it allows the model to infer this from the data. The inference relies on the **Hierarchical Dirichlet Process (HDP)** and the **Chinese Restaurant Franchise (CRF)** metaphor.

---

## Generative Process

### Global and Local Distributions

1. **Global Topic Distribution:**

   $$
   G_0 \sim \text{DP}(\gamma, H), \quad \text{with } H = \text{Dir}(\eta)
   $$

   * $G_0$: A global distribution over topics.
   * $\gamma$: Concentration parameter controlling how likely new topics are introduced.
   * $H$: A Dirichlet prior over word distributions (each topic).

2. **Document-Level Topic Distribution:**

   $$
   G_d \sim \text{DP}(\alpha, G_0)
   $$

   * For each document $d$, a distribution $G_d$ is drawn from a DP centered at $G_0$.
   * $\alpha$: Concentration parameter influencing topic reuse within documents.

---

## Parameters Summary

* $\alpha$: Document-level concentration parameter.
* $\gamma$: Corpus-level concentration parameter.
* $\eta$: Dirichlet prior over word distributions per topic.
* $W$: Size of the vocabulary.
* $D$: Number of documents.

---

## The Chinese Restaurant Franchise Metaphor

* Each **document** = a **restaurant**.
* Each **word token** = a **customer**.
* Each **table** in a restaurant = a latent topic **usage** within that document.
* Each **dish** = a **shared topic** across documents.

This metaphor allows topics to be shared globally (across documents) while being instantiated locally.

---

## Gibbs Sampling Algorithm (Collapsed Inference)

### Step 1: Initialization

Randomly assign each word to a table (topic usage) and assign each table a topic.

---

### Step 2: Sampling Table Assignment for Word $w$

#### A. Existing Table

Probability that word $w$ sits at an existing table $t$:

$$
P(t) \propto n_{dt} \cdot \frac{n_{k_t w} + \eta}{n_{k_t \cdot} + W\eta}
$$

* $n_{dt}$: Number of words assigned to table $t$ in document $d$.
* $n_{k_t w}$: Number of times word $w$ is assigned to topic $k_t$.
* $n_{k_t \cdot}$: Total number of words assigned to topic $k_t$.
* Likelihood term $\frac{n_{k_t w} + \eta}{n_{k_t \cdot} + W\eta}$ = smoothed estimate of word probability under topic $k_t$.

#### B. New Table

Probability of creating a new table:

$$
P(t_{\text{new}}) \propto \alpha \cdot \left[ \sum_k \frac{m_{\cdot k}}{m_{\cdot\cdot} + \gamma} \cdot \frac{n_{kw} + \eta}{n_{k\cdot} + W\eta} + \frac{\gamma}{m_{\cdot\cdot} + \gamma} \cdot \frac{\eta}{W\eta} \right]
$$

**Explanation:**

* $\alpha$: Encourages starting new tables in a document.
* First term: probability of assigning the new table to an existing topic $k$, weighted by its usage across all documents ($m_{\cdot k}$).
* Second term: probability of assigning the new table to a **new topic**, integrating over $H$.

---

### Step 3: Assign New Table to Topic

After a new table is created, assign it to a topic:

* **Existing topic**:

$$
P(k) \propto m_{\cdot k} \cdot \frac{n_{kw} + \eta}{n_{k\cdot} + W\eta}
$$

* **New topic**:

$$
P(k_{\text{new}}) \propto \gamma \cdot \frac{\eta}{W\eta}
$$

Where:

* $m_{\cdot k}$: Number of tables across all documents assigned to topic $k$.
* $n_{kw}$: Count of word $w$ under topic $k$.

---

### Step 4: Update Counts

* $n_{kw}$: Word-topic count matrix.
* $n_{k\cdot}$: Total word count per topic.
* $m_{\cdot k}$: Table-topic counts.
* Table and topic assignments per word are updated accordingly.

---

## Topic-Word Distribution (Posterior Estimate)

After convergence:

$$
\phi_{kw} = \frac{n_{kw} + \eta}{n_{k\cdot} + W\eta}
$$

This is the **posterior estimate** of the probability of word $w$ under topic $k$.

---

## Convergence Metrics

### Log-Likelihood (Approximate)

$$
\mathcal{L} \approx \sum_{d,n} \log P(w_{dn} \mid z_{dn})
$$

Where:

$$
P(w_{dn} \mid z_{dn} = k) = \frac{n_{kw_{dn}} + \eta}{n_{k\cdot} + W\eta}
$$

### Number of Active Topics

* The number of topics $T$ with non-zero word counts is tracked.

---

## Practical Tips

* Carefully initialize topics for faster convergence.
* Removing stopwords improves model interpretability.
* The number of active topics typically stabilizes within a few iterations.
* HDP-LDA adapts its complexity to the data size and structure.

---

## References

* Teh, Y. W., Jordan, M. I., Beal, M. J., & Blei, D. M. (2006). *Hierarchical Dirichlet Processes*. Journal of the American Statistical Association.
* Blei, D. M., Ng, A. Y., & Jordan, M. I. (2003). *Latent Dirichlet Allocation*. Journal of Machine Learning Research.
