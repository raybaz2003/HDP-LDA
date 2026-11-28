In **HDP-LDA (Hierarchical Dirichlet Process Latent Dirichlet Allocation)**, there are two levels of Dirichlet Processes (DPs), each modeling a different part of the data structure. These two levels correspond to:

---

### **1. Global Level DP: Topic Distribution Across the Corpus**

* **DP Parameters**: `G₀ ∼ DP(γ, H)`
* **Role**: This Dirichlet Process defines the *shared set of topics* across all documents.
* **Controlled by `gamma`**: The concentration parameter `γ` influences how many global topics will be used (i.e. the diversity across documents).
* **Mechanism**: It acts as a **global prior** over topics; topics themselves are distributions over words (sampled from a Dirichlet with parameter `η`).
* **In code**: Implemented by the `self.topics` list and `self.topic_word_counts` matrix. New topics are added when new tables are assigned unique global topics.

---

### **2. Document-Level DP: Table-to-Topic Assignments per Document**

* **DP Parameters**: `G_d ∼ DP(α, G₀)`
* **Role**: This DP governs how each document mixes the global topics, allowing for different topic proportions in each document.
* **Controlled by `alpha`**: The concentration parameter `α` influences how many **local tables (i.e., subtopics)** each document uses.
* **Chinese Restaurant Franchise Analogy**: Each document is like a restaurant, each word sits at a table, each table is assigned a dish (topic) from a global menu.
* **In code**: Managed via `self.word_table_assignments`, `self.table_topic_assignments`, and `self.table_counts`. The tables correspond to clusters of words in a document, each of which is assigned a topic (from the global DP).

---

### Summary of the Hierarchy:

```
         Global DP (γ)      → Topics (shared across all documents)
             ↓
   Document DP (α)          → Table-topic assignments (how each document uses topics)
             ↓
     Words in documents     → Word-table-topic assignments (actual usage of topics)
```

Together, these two levels allow HDP-LDA to model an *unbounded number of topics* and assign them flexibly across documents, without requiring a predefined number of topics as in traditional LDA.
