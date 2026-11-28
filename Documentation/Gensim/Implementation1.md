# 📄 HDP Topic Modeling with Gensim

This document summarizes a Python implementation of **Hierarchical Dirichlet Process (HDP) topic modeling** using Gensim.

## 🔧 Implementation Steps

1. **Import Libraries**

   * `gensim`, `nltk` for natural language processing.
   * Downloaded and loaded NLTK stopwords.

2. **Input Data**

   * A small corpus of 10 English documents covering various topics: animals, physics, and cooking.

3. **Preprocessing**

   * Tokenization using `simple_preprocess`.
   * Removal of stopwords using NLTK's English stopword list.

4. **Corpus and Dictionary Creation**

   * Used `gensim.corpora.Dictionary` to map words to IDs.
   * Converted documents to Bag-of-Words representation.

5. **Training the HDP Model**

   * Trained an `HdpModel` on the corpus with Gensim.

6. **Topic Extraction**

   * Printed the top 10 topics with 5 keywords each.
   * Displayed the topic distribution for each document.

## 🧠 Example Topics Extracted

Topics consisted of keywords like:

* **Topic 0**: `0.041*olive + 0.035*used + 0.034*nearly + 0.033*cats + 0.032*cooking`
* **Topic 1**: `0.038*physics + 0.036*experiments + 0.034*require + 0.033*years + 0.032*preparation`
* **Topic 2**: `0.037*bread + 0.036*baking + 0.035*requires + 0.034*yeast + 0.033*flour`

### Topic Weights in HDP-LDA Topic Modeling

In HDP-LDA (Hierarchical Dirichlet Process-Latent Dirichlet Allocation) output, the weights represent the probability or importance of each word within a given topic.

#### What the weights represent:

- Each topic is essentially a **probability distribution over words** in your vocabulary
- The numbers (like 0.011, 0.009, etc.) indicate the **probability** of that word appearing given the topic
- Higher weights mean the word is more strongly associated with or characteristic of that topic
- For each topic, these probabilities would sum to 1 across the entire vocabulary (you're only seeing the top 5 words per topic)

### Interpretation example:

For Topic 0: `0.011*war + 0.011*vietnam + 0.010*vietnamese + 0.009*communist + 0.008*immense`

This means if you randomly selected a word from Topic 0, there's a:
- 1.1% chance it would be "war"
- 1.1% chance it would be "vietnam"
- 1.0% chance it would be "vietnamese" 
- And so on...

These top words help you interpret what the topic represents - in this case, clearly the Vietnam War (matching your first document).

The weights might seem small because they're distributed across thousands of possible words in your vocabulary, with only the highest probability words being shown.

### 📊 Example Document Topic Distribution

Each document was associated with a mixture of topics. Example:

```
Document 1:
  Topic 0: 0.3942
  Topic 1: 0.2387
  Topic 2: 0.1405
  ...
```

This shows the **proportion of each topic** present in the document.

## ✅ Conclusion

The HDP model effectively discovered **latent topics** across a small, diverse set of documents without needing to predefine the number of topics, showcasing its **nonparametric** power for unsupervised text analysis.

---
