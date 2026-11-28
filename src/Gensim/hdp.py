from gensim.models import HdpModel
from gensim.corpora import Dictionary
from gensim.utils import simple_preprocess
from nltk.corpus import stopwords
import nltk
import re
import matplotlib.pyplot as plt

# Step 1: Download stopwords (first time only)
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

# Step 2: Load documents from doc.txt
def load_documents(file_path):
    with open(file_path, 'r', encoding='utf-8') as file:
        content = file.read()
    
    # Split content by document headers
    doc_pattern = r'### DOCUMENT \d+\n(.*?)(?=### DOCUMENT \d+|\Z)'
    documents = re.findall(doc_pattern, content, re.DOTALL)
    
    # Clean up the documents (remove extra whitespace)
    documents = [doc.strip() for doc in documents]
    
    return documents

# Load documents from file
doc_file_path = './data/doc.txt'
documents = load_documents(doc_file_path)

# Print document count for verification
print(f"Loaded {len(documents)} documents from {doc_file_path}")

# Step 3: Enhanced preprocessing for the documents
def preprocess(doc):
    # Import the tokenizer
    wpt = nltk.WordPunctTokenizer()
    
    # Remove special characters and non-alphabetic characters
    doc = re.sub(r"[^a-zA-Z\s]", "", doc, flags=re.IGNORECASE)
    
    # Convert to lowercase and strip whitespace
    doc = doc.lower().strip()
    
    # Tokenize using NLTK's WordPunctTokenizer
    tokens = wpt.tokenize(doc)
    
    # Filter out stopwords
    filtered_tokens = [token for token in tokens if token not in stop_words and len(token) > 1]
    
    return filtered_tokens

tokenized_docs = [preprocess(doc) for doc in documents]

# Step 4: Create dictionary and corpus
dictionary = Dictionary(tokenized_docs)
corpus = [dictionary.doc2bow(doc) for doc in tokenized_docs]

# Step 5: Train HDP model with convergence tracking
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

max_iterations = 100  # Number of iterations to track
metrics = {
    'topic_coherence': [],  # Changed from perplexity to topic coherence
    'num_topics': []        # Number of active topics
}

# Initial model with default parameters
hdp_model = HdpModel(
    corpus=corpus, 
    id2word=dictionary,
    gamma=1,  # Hyperparameter for topic distribution
    alpha=1,   # Hyperparameter for document-topic distribution
    eta=1     # Hyperparameter for topic-word distribution
)

# Track initial metrics
# Calculate average cosine distance between topics as a quality measure
topic_vectors = hdp_model.get_topics()
coherence = 0
if len(topic_vectors) > 1:  # Need at least 2 topics to calculate coherence
    # Average similarity between topics (lower is better - more distinct topics)
    sim_matrix = cosine_similarity(topic_vectors)
    np.fill_diagonal(sim_matrix, 0)  # Remove self-similarity
    coherence = -np.mean(sim_matrix)  # Negative because lower similarity = better coherence
metrics['topic_coherence'].append(coherence)

# Count active topics (topics with non-trivial probability mass)
active_topics = len([i for i, topic in enumerate(topic_vectors) if np.sum(topic) > 0.0001])
metrics['num_topics'].append(active_topics)

# Update the model and track metrics for remaining iterations
for i in range(1, max_iterations):
    print(f"Running iteration {i+1}/{max_iterations}")
    
    # Update the model - each call to update() does one more iteration
    hdp_model.update(corpus)
    
    # Track metrics - using topic coherence instead of perplexity
    topic_vectors = hdp_model.get_topics()
    coherence = 0
    if len(topic_vectors) > 1:
        sim_matrix = cosine_similarity(topic_vectors)
        np.fill_diagonal(sim_matrix, 0)
        coherence = -np.mean(sim_matrix)
    metrics['topic_coherence'].append(coherence)
    
    # Count active topics correctly
    active_topics = len([i for i, topic in enumerate(topic_vectors) if np.sum(topic) > 0.0001])
    metrics['num_topics'].append(active_topics)

# Plot convergence metrics
plt.figure(figsize=(12, 5))

# Plot topic coherence (proxy for model quality)
plt.subplot(1, 2, 1)
plt.plot(metrics['topic_coherence'], 'b-')
plt.title('Topic Coherence')
plt.xlabel('Iteration')
plt.ylabel('Coherence (higher is better)')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('hdp_convergence.png')
plt.show()

# Step 6: Print topics
topics = hdp_model.print_topics(num_words=5)
for topic_id, topic in topics:
    print(f"Topic {topic_id}: {topic}")

# Get topic distribution for each document
for i, bow in enumerate(corpus):
    topic_dist = hdp_model[bow]
    print(f"Document {i + 1}:")
    for topic_id, prob in topic_dist:
        print(f"  Topic {topic_id}: {prob:.4f}")
    print()