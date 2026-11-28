import random
from collections import Counter
import re
import nltk
import numpy as np
import sys
import os

# Add the preprocessing module to the path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'preprocessing'))

try:
    from preprocessing import WordPreprocessor
    PREPROCESSING_AVAILABLE = True
except ImportError:
    PREPROCESSING_AVAILABLE = False
    print("Warning: preprocessing.py not found. Only basic preprocessing will be available.")


class DocumentProcessor:
    """Handles document loading and preprocessing."""
    
    @staticmethod
    def load_documents(file_path):
        """Load documents from file with ### DOCUMENT format."""
        with open(file_path, 'r', encoding='utf-8') as file:
            content = file.read()
        doc_pattern = r'### DOCUMENT \d+\n(.*?)(?=### DOCUMENT \d+|\Z)'
        documents = re.findall(doc_pattern, content, re.DOTALL)
        return [doc.strip() for doc in documents]
    
    @staticmethod
    def preprocess_document(doc_text, stop_words):
        """Preprocess a single document by tokenizing and filtering."""
        wpt = nltk.WordPunctTokenizer()
        doc_text = re.sub(r"[^a-zA-Z\s]", "", doc_text, flags=re.IGNORECASE)
        doc_text = doc_text.lower().strip()
        tokens = wpt.tokenize(doc_text)
        return [token for token in tokens if token not in stop_words and len(token) > 1]
    
    @staticmethod
    def apply_word2vec_preprocessing(documents, **kwargs):
        """Apply Word2Vec-based preprocessing to cluster related words."""
        if not PREPROCESSING_AVAILABLE:
            raise ImportError("preprocessing.py module is not available")
        
        print("Applying Word2Vec-based preprocessing...")
        
        # Initialize preprocessor with custom parameters if provided
        preprocessor = WordPreprocessor(**kwargs)
        
        # Process documents
        clusters = preprocessor.process_documents(documents)
        
        preprocessor.print_results()
        
        print("Word2Vec preprocessing completed.")
        
        print(f"Found {len(clusters)} word clusters")
        
        # Print cluster information
        if clusters:
            print("\nWord clusters found:")
            for cluster_id, words in sorted(clusters.items()):
                if len(words) >= 2:  # Only show meaningful clusters
                    print(f"{cluster_id}: {', '.join(words)}")
        
        return clusters
    
    @staticmethod
    def replace_words_with_clusters(documents, clusters):
        """Replace individual words with their cluster representatives in documents."""
        if not clusters:
            print("No clusters found. Using original words.")
            return documents

        # Create word-to-cluster mapping
        word_to_cluster = {}
        cluster_representatives = {}
        
        for cluster_id, words in clusters.items():
            # Use the first word in the cluster as the representative
            representative = min(words)  # Use lexicographically first word
            cluster_representatives[cluster_id] = representative
            
            for word in words:
                word_to_cluster[word] = representative
        
        print(f"Created {len(cluster_representatives)} cluster representatives")
        
        # Replace words in documents with cluster representatives
        processed_documents = []
        for doc in documents:
            processed_doc = []
            for word in doc:
                if word in word_to_cluster:
                    processed_doc.append(word_to_cluster[word])
                else:
                    processed_doc.append(word)
            processed_documents.append(processed_doc)
        
        # Update word_to_index mapping to use cluster representatives
        unique_words = set()
        for doc in processed_documents:
            unique_words.update(doc)
        
        new_word_to_index = {word: idx for idx, word in enumerate(sorted(unique_words))}
              
        return processed_documents, new_word_to_index


class VocabularyManager:
    """Manages vocabulary creation and word-index mappings."""
    
    def __init__(self):
        self.vocabulary = []
        self.word_to_index = {}
        self.index_to_word = {}
        self.size = 0
    
    def build_vocabulary(self, raw_documents):
        """Build vocabulary from raw documents and return indexed documents."""
        self.vocabulary = list(set(word for doc in raw_documents for word in doc))
        self.word_to_index = {word: idx for idx, word in enumerate(self.vocabulary)}
        self.index_to_word = {idx: word for word, idx in self.word_to_index.items()}
        self.size = len(self.vocabulary)
        
        documents = [[self.word_to_index[word] for word in doc] for doc in raw_documents]
        return documents
    
    def build_vocabulary_with_mapping(self, raw_documents, word_to_index):
        """Build vocabulary using provided word-to-index mapping."""
        self.word_to_index = word_to_index
        self.index_to_word = {idx: word for word, idx in self.word_to_index.items()}
        self.vocabulary = list(self.word_to_index.keys())
        self.size = len(self.vocabulary)
        
        documents = [[self.word_to_index[word] for word in doc if word in self.word_to_index] 
                    for doc in raw_documents]
        return documents


class ProbabilityCalculator:
    """Handles probability calculations for HDP-LDA."""
    
    @staticmethod
    def compute_word_likelihood_given_topic(topic_word_counts, topic_idx, word_idx, eta, vocab_size):
        """Compute P(word|topic) using Dirichlet-multinomial."""
        numerator = topic_word_counts[topic_idx, word_idx] + eta
        denominator = topic_word_counts[topic_idx].sum() + vocab_size * eta
        return numerator / denominator
    
    @staticmethod
    def compute_marginal_likelihood_under_prior(eta, vocab_size):
        """Compute marginal likelihood under Dirichlet prior."""
        return eta / (vocab_size * eta)
    
    @staticmethod
    def normalize_probabilities(probabilities):
        """Normalize probabilities to sum to 1."""
        probs = np.array(probabilities)
        return probs / probs.sum()


class TableManager:
    """Manages table-related operations in HDP-LDA."""
    
    @staticmethod
    def remove_empty_table(table_assignments, table_counts, table_idx):
        """Remove empty table and update indices."""
        del table_assignments[table_idx]
        del table_counts[table_idx]
    
    @staticmethod
    def update_table_indices_after_removal(word_table_assignments, removed_table_idx):
        """Update table indices after a table is removed."""
        for i, table_idx in enumerate(word_table_assignments):
            if table_idx is not None and table_idx > removed_table_idx:
                word_table_assignments[i] -= 1

class CountManager:
    """Manages count updates and decrements in HDP-LDA."""
    
    @staticmethod
    def decrement_topic_word_count(topic_word_counts, topic_idx, word_idx):
        """Safely decrement topic-word count."""
        topic_word_counts[topic_idx, word_idx] -= 1
        if topic_word_counts[topic_idx, word_idx] < 0:
            topic_word_counts[topic_idx, word_idx] = 0
    
    @staticmethod
    def increment_topic_word_count(topic_word_counts, topic_idx, word_idx):
        """Increment topic-word count."""
        topic_word_counts[topic_idx, word_idx] += 1
    
    @staticmethod
    def update_table_count(table_counts, table_idx, increment=True):
        """Update table count by incrementing or decrementing."""
        if increment:
            if table_idx == len(table_counts):
                table_counts.append(1)
            else:
                table_counts[table_idx] += 1
        else:
            table_counts[table_idx] -= 1


class HDP_LDA:
    """
    Hierarchical Dirichlet Process Latent Dirichlet Allocation (HDP-LDA),
    a topic model designed for text documents. Optimized version.
    """
    
    def __init__(self, alpha, gamma, eta, W, max_iter):
        """Initialize the HDP-LDA model with hyperparameters."""
        self.alpha = alpha  # Dirichlet prior for new topics
        self.gamma = gamma  # Dirichlet prior for table assignments
        self.eta = eta      # Dirichlet prior for word-topic distributions
        self.W = W          # Vocabulary size
        self.max_iter = max_iter # Maximum number of iterations for Gibbs sampling
        
        # Core data structures
        self.D = None   # Number of documents
        self.documents = [] 
        self.topics = []
        
        # Assignment structures
        self.word_table_assignments = []
        self.word_topic_assignments = []
        self.table_topic_assignments = []
        
        # Count structures
        self.table_counts = []
        self.topic_word_counts = []
        
        # OPTIMIZATION: Cache frequently computed values
        self.topic_table_counts = []  # Cache for _count_tables_for_topic
        self.topic_word_sums = []     # Cache for topic word sums
        self.total_tables_cache = 0   # Cache for total tables
        
        # Vocabulary manager
        self.vocab_manager = VocabularyManager()
        
        # Helper classes
        self.prob_calc = ProbabilityCalculator()
        self.table_manager = TableManager()
        self.count_manager = CountManager()
    
    @property
    def vocabulary(self):
        """Return the vocabulary managed by the VocabularyManager."""
        return self.vocab_manager.vocabulary
    
    @property
    def word_to_index(self):
        """Return the word-to-index mapping managed by the VocabularyManager."""
        return self.vocab_manager.word_to_index
    
    @property
    def index_to_word(self):
        """Return the index-to-word mapping managed by the VocabularyManager."""
        return self.vocab_manager.index_to_word
    
    def initialize_vocabulary(self, raw_documents, custom_word_to_index=None):
        """Initialize vocabulary and convert documents to word indices."""
        if custom_word_to_index is not None:
            indexed_documents = self.vocab_manager.build_vocabulary_with_mapping(
                raw_documents, custom_word_to_index
            )
        else:
            indexed_documents = self.vocab_manager.build_vocabulary(raw_documents)
        
        self.W = self.vocab_manager.size
        return indexed_documents
    
    def get_topic_distributions(self):
        """Compute topic-word distributions using Dirichlet-multinomial."""
        if (self.topic_word_counts is None or 
            not hasattr(self.topic_word_counts, 'shape') or 
            self.topic_word_counts.shape[0] == 0 or 
            self.W <= 0):
            return np.array([])

        numerator = self.topic_word_counts + self.eta
        denominator = self.topic_word_sums[:, np.newaxis] + (self.W * self.eta)
        return numerator / denominator
    
    def run(self, documents, apply_merging=False, similarity_threshold=0.75):
        """Run the HDP-LDA algorithm on the given documents."""
        # --- Initialization ---
        self.initialize_model(documents)
        self.initialize_assignments_and_caches()
        
        # --- Inference ---
        self.gibbs_sampling()
        
        # --- Post-processing ---
        if apply_merging:
            self.merge_similar_topics(similarity_threshold)

    def initialize_model(self, documents):
        """Initialize model with documents and empty data structures."""
        self.D = len(documents) # Number of documents
        self.documents = documents
        self.topics = []
        self.topic_word_counts = np.zeros((0, self.W), dtype=int)
        
        # Initialize empty assignment lists
        self.word_topic_assignments = [[] for _ in range(self.D)]
        self.word_table_assignments = [[] for _ in range(self.D)]
        self.table_topic_assignments = [[] for _ in range(self.D)]
        self.table_counts = [[] for _ in range(self.D)]

    def initialize_assignments_and_caches(self):
        """Initialize random assignments for all words in all documents."""
        for d in range(self.D):
            self.initialize_document_assignments(d)
        
        # --- Initialize counts and caches for performance ---
        self.topic_table_counts = np.zeros(len(self.topics), dtype=int)
        self.topic_word_sums = np.zeros(len(self.topics), dtype=int)
        self.total_tables_cache = 0
        
        for d in range(self.D):
            self.total_tables_cache += len(self.table_topic_assignments[d])
            for topic_idx in self.table_topic_assignments[d]:
                self.topic_table_counts[topic_idx] += 1
        
        if len(self.topics) > 0:
            self.topic_word_sums = self.topic_word_counts.sum(axis=1)
    
    def initialize_document_assignments(self, doc_idx):
        """Initialize assignments for a single document."""
        doc = self.documents[doc_idx]
        doc_table_assignments = []
        doc_topic_assignments = []
        doc_table_to_topic = []
        doc_table_counts = []
        
        for word_idx in doc:
            
            # --- Choose table (new or existing) ---
            table_idx = np.random.choice(range(len(doc_table_to_topic) + 1)) # new table is last index
            
            # --- Assign topic to the table ---
            if table_idx == len(doc_table_to_topic):  # New table
                topic_idx = self.create_new_topic()
                doc_table_to_topic.append(topic_idx)
            else:  # Existing table
                topic_idx = doc_table_to_topic[table_idx]
            
            # --- Update assignments ---
            doc_table_assignments.append(table_idx)
            doc_topic_assignments.append(topic_idx)

            if table_idx == len(doc_table_counts):  # New table
                doc_table_counts.append(1)
            else:  # Existing table, increment count
                doc_table_counts[table_idx] += 1
            
            # Check if we need to expand topic_word_counts matrix
            self.topic_word_counts = self.expand_topic_word_counts_if_needed(topic_idx + 1)
            self.count_manager.increment_topic_word_count(
                self.topic_word_counts, topic_idx, word_idx
            )
        
        # --- Store document assignments ---
        self.word_table_assignments[doc_idx] = doc_table_assignments
        self.word_topic_assignments[doc_idx] = doc_topic_assignments
        self.table_topic_assignments[doc_idx] = doc_table_to_topic
        self.table_counts[doc_idx] = doc_table_counts
    
    def create_new_topic(self):
        """Create a new global topic and expand topic_word_counts matrix."""
        topic_idx = len(self.topics)
        
        # Create new topic with Dirichlet prior
        self.topics.append(np.random.dirichlet(np.ones(self.W) * self.eta))
        
        # Expand topic_word_counts matrix
        self.topic_word_counts = self.expand_topic_word_counts_if_needed(
            topic_idx + 1
        )
        
        return topic_idx

    def expand_topic_word_counts_if_needed(self, required_topics):
        """Expand topic_word_counts matrix to accommodate new topics."""
        current_topics = self.topic_word_counts.shape[0]
        if current_topics < required_topics:
            additional_rows = required_topics - current_topics
            new_rows = np.zeros((additional_rows, self.W), dtype=int)
            return np.vstack([self.topic_word_counts, new_rows])
        return self.topic_word_counts
    
    def gibbs_sampling(self):
        """Perform Gibbs sampling to update assignments."""
        for iteration in range(self.max_iter):
            self._perform_sampling_iteration()
            # OPTIMIZATION: Print less frequently
            if iteration % 10 == 0 or iteration == self.max_iter - 1:
                self._print_iteration_info(iteration)
    
    def _perform_sampling_iteration(self):
        """Perform one iteration of Gibbs sampling."""
        for d in range(self.D):
            for n, word in enumerate(self.documents[d]):
                self._sample_word_assignment(d, n, word)
    
    def _sample_word_assignment(self, doc_idx, word_pos, word_idx):
        """Sample new assignment for a single word."""
        # Step 1: Remove current assignment
        self._decrement_counts(doc_idx, word_pos, word_idx)
        
        # Step 2: Compute table probabilities
        table_probs = self._compute_table_probabilities(doc_idx, word_idx)
        
        # Step 3: Sample new table
        new_table_idx = np.random.choice(len(table_probs), p=table_probs)
        
        # Step 4: Determine topic for the table
        new_topic_idx = self._get_topic_for_table(doc_idx, new_table_idx, word_idx)
        
        # Step 5: Update assignments and counts
        self._update_assignments_and_counts(doc_idx, word_pos, word_idx, new_table_idx, new_topic_idx)
    
    def _compute_table_probabilities(self, doc_idx, word_idx):
        """Compute probabilities for existing and new tables."""
        num_existing_tables = len(self.table_topic_assignments[doc_idx])
        table_probs = np.zeros(num_existing_tables + 1)
        
        # OPTIMIZATION: Vectorized computation for existing tables
        if num_existing_tables > 0:
            topic_indices = np.array(self.table_topic_assignments[doc_idx])
            table_counts = np.array(self.table_counts[doc_idx])
            
            # Vectorized likelihood computation
            numerators = self.topic_word_counts[topic_indices, word_idx] + self.eta
            denominators = self.topic_word_sums[topic_indices] + self.W * self.eta
            likelihoods = numerators / denominators
            
            table_probs[:num_existing_tables] = table_counts * likelihoods
        
        # New table probability
        table_probs[num_existing_tables] = self._compute_new_table_probability_optimized(word_idx)
        
        # Normalize
        table_probs /= table_probs.sum()
        return table_probs
    
    def _compute_new_table_probability_optimized(self, word_idx):
        """OPTIMIZED: Compute probability for creating a new table using caches."""
        if len(self.topics) == 0:
            prior_likelihood = self.eta / (self.W * self.eta)
            return self.alpha * (self.gamma / (self.total_tables_cache + self.gamma)) * prior_likelihood
        
        # Component 1: Existing topics (vectorized)
        topic_indices = np.arange(len(self.topics))
        numerators = self.topic_word_counts[topic_indices, word_idx] + self.eta
        denominators = self.topic_word_sums[topic_indices] + self.W * self.eta
        likelihoods = numerators / denominators
        
        topic_contributions = (self.topic_table_counts[topic_indices] / 
                              (self.total_tables_cache + self.gamma)) * likelihoods
        new_table_prob = topic_contributions.sum()
        
        # Component 2: New topic
        prior_likelihood = self.eta / (self.W * self.eta)
        new_table_prob += (self.gamma / (self.total_tables_cache + self.gamma)) * prior_likelihood
        
        return self.alpha * new_table_prob
    
    def _print_iteration_info(self, iteration):
        """Print concise iteration information."""
        # Count only topics that have words assigned (truly active)
        num_active_topics = np.sum(self.topic_word_sums > 0) if len(self.topic_word_sums) > 0 else 0
        print(f"Iteration {iteration+1}/{self.max_iter} - Active Topics: {num_active_topics}")
        
    def _decrement_counts(self, doc_idx, word_pos, word_idx):
        """Decrement counts and handle empty tables."""
        current_table = self.word_table_assignments[doc_idx][word_pos]
        current_topic = self.table_topic_assignments[doc_idx][current_table]
        
        # Decrement topic-word count and update cache
        self.count_manager.decrement_topic_word_count(
            self.topic_word_counts, current_topic, word_idx
        )
        self.topic_word_sums[current_topic] -= 1
        
        # Decrement table count
        self.count_manager.update_table_count(
            self.table_counts[doc_idx], current_table, increment=False
        )
        
        # Handle empty table
        if self.table_counts[doc_idx][current_table] == 0:
            self._handle_empty_table(doc_idx, word_pos, current_table, current_topic)
        else:
            self.word_table_assignments[doc_idx][word_pos] = None
        
        return current_table, current_topic
    
    def _handle_empty_table(self, doc_idx, word_pos, table_idx, topic_idx):
        """Handle removal of an empty table."""
        # Update caches
        self.topic_table_counts[topic_idx] -= 1
        self.total_tables_cache -= 1
        
        # Remove table from assignments and counts
        self.table_manager.remove_empty_table(
            self.table_topic_assignments[doc_idx], 
            self.table_counts[doc_idx], 
            table_idx
        )
        
        # Update table indices
        self.table_manager.update_table_indices_after_removal(
            self.word_table_assignments[doc_idx], table_idx
        )
        
        # Mark current word for reassignment
        self.word_table_assignments[doc_idx][word_pos] = None
    
    def _compute_existing_table_probability(self, doc_idx, table_idx, word_idx):
        """Compute probability for an existing table."""
        topic_idx = self.table_topic_assignments[doc_idx][table_idx]
        likelihood = self.prob_calc.compute_word_likelihood_given_topic(
            self.topic_word_counts, topic_idx, word_idx, self.eta, self.W
        )
        return self.table_counts[doc_idx][table_idx] * likelihood
    
    def _compute_new_table_probability(self, doc_idx, word_idx):
        """Compute probability for creating a new table."""
        new_table_prob = 0
        total_tables = self._count_total_tables()
        
        # Component 1: Existing topics
        for topic_idx in range(len(self.topics)):
            topic_table_count = self._count_tables_for_topic(topic_idx)
            likelihood = self.prob_calc.compute_word_likelihood_given_topic(
                self.topic_word_counts, topic_idx, word_idx, self.eta, self.W
            )
            new_table_prob += (topic_table_count / (total_tables + self.gamma)) * likelihood
        
        # Component 2: New topic
        prior_likelihood = self.prob_calc.compute_marginal_likelihood_under_prior(self.eta, self.W)
        new_table_prob += (self.gamma / (total_tables + self.gamma)) * prior_likelihood
        
        return self.alpha * new_table_prob
    
    def _count_total_tables(self):
        """Count total number of tables across all documents."""
        return self.total_tables_cache
    
    def _count_tables_for_topic(self, topic_idx):
        """Count tables serving a specific topic."""
        return self.topic_table_counts[topic_idx]
    
    def _get_topic_for_table(self, doc_idx, table_idx, word_idx):
        """Get topic index for a table (existing or new)."""
        if table_idx == len(self.table_topic_assignments[doc_idx]):
            return self._assign_new_table_to_topic(doc_idx, word_idx)
        else:
            return self.table_topic_assignments[doc_idx][table_idx]
    
    def _assign_new_table_to_topic(self, doc_idx, word_idx):
        """Assign new table to a topic (existing or new)."""
        topic_probs = []
        
        # Existing topics
        for topic_idx in range(len(self.topics)):
            topic_table_count = self.topic_table_counts[topic_idx]
            likelihood = self.prob_calc.compute_word_likelihood_given_topic(
                self.topic_word_counts, topic_idx, word_idx, self.eta, self.W
            )
            topic_probs.append(topic_table_count * likelihood)
        
        # New topic
        prior_likelihood = self.prob_calc.compute_marginal_likelihood_under_prior(self.eta, self.W)
        topic_probs.append(self.gamma * prior_likelihood)
        
        # Sample topic
        normalized_probs = self.prob_calc.normalize_probabilities(topic_probs)
        new_topic_idx = np.random.choice(len(normalized_probs), p=normalized_probs)
        
        # --- Create new topic if needed --- 
        if new_topic_idx == len(self.topics):
            self.create_new_topic()
            # --- Update caches for new topic ---
            self.topic_table_counts = np.append(self.topic_table_counts, 0)
            self.topic_word_sums = np.append(self.topic_word_sums, 0)
        
        # Add table assignment and update caches
        self.table_topic_assignments[doc_idx].append(new_topic_idx)
        self.topic_table_counts[new_topic_idx] += 1
        self.total_tables_cache += 1
        
        return new_topic_idx
    
    def _update_assignments_and_counts(self, doc_idx, word_pos, word_idx, table_idx, topic_idx):
        """Update all assignments and counts after sampling."""
        # Update assignments
        self.word_table_assignments[doc_idx][word_pos] = table_idx
        self.word_topic_assignments[doc_idx][word_pos] = topic_idx
        
        # Update counts and caches
        self.count_manager.increment_topic_word_count(
            self.topic_word_counts, topic_idx, word_idx
        )
        self.topic_word_sums[topic_idx] += 1
        
        self.count_manager.update_table_count(
            self.table_counts[doc_idx], table_idx, increment=True
        )
        
    def merge_similar_topics(self, similarity_threshold=0.75):
        """
        Merge similar topics based on cosine similarity of their word distributions.
        
        Args:
            similarity_threshold (float): Threshold for merging topics (0.0 to 1.0)
        """
        try:
            from sklearn.metrics.pairwise import cosine_similarity
        except ImportError:
            print("Warning: scikit-learn not available. Skipping topic merging.")
            return
        
        if len(self.topics) <= 1:
            print("Not enough topics to merge.")
            return
        
        print(f"\nMerging similar topics (threshold: {similarity_threshold})...")
        
        # Get topic distributions
        topic_dists = self.get_topic_distributions()
        if topic_dists.shape[0] == 0:
            print("No topic distributions available for merging.")
            return
        
        # Calculate cosine similarity matrix
        sim_matrix = cosine_similarity(topic_dists)
        np.fill_diagonal(sim_matrix, 0)  # Ignore self-similarity
        
        # Find topics to merge - following original logic
        merged_map = {}
        for i in range(len(topic_dists)):
            for j in range(i + 1, len(topic_dists)):
                if sim_matrix[i, j] > similarity_threshold:
                    merged_map[j] = i  # Merge topic j into topic i
        
        if not merged_map:
            print("No similar topics found to merge.")
            return
        
        print(f"Merging {len(merged_map)} topics...")
        
        # Merge topic word counts - following original logic
        for j, i in merged_map.items():
            self.topic_word_counts[i] += self.topic_word_counts[j]
        
        # Update all topic assignments in documents - following original logic
        for d in range(self.D):
            # Update word-topic assignments
            self.word_topic_assignments[d] = [
                merged_map.get(t, t) for t in self.word_topic_assignments[d]
            ]
            # Update table-topic assignments
            self.table_topic_assignments[d] = [
                merged_map.get(t, t) for t in self.table_topic_assignments[d]
            ]
        
        # Identify which topics to keep - following original logic
        to_keep = sorted(set(t for doc in self.word_topic_assignments for t in doc))
        old_to_new = {old: new for new, old in enumerate(to_keep)}
        
        # Reindex all topic IDs to be contiguous - following original logic
        for d in range(self.D):
            self.word_topic_assignments[d] = [
                old_to_new[t] for t in self.word_topic_assignments[d]
            ]
            self.table_topic_assignments[d] = [
                old_to_new[t] for t in self.table_topic_assignments[d]
            ]
        
        # Keep only the necessary topic structures - following original logic
        self.topic_word_counts = self.topic_word_counts[to_keep, :]
        self.topics = [self.topics[i] for i in to_keep]
        
        # Update caches (needed for the optimized version)
        self.topic_word_sums = self.topic_word_counts.sum(axis=1)
        self.topic_table_counts = np.zeros(len(self.topics), dtype=int)
        
        # Recalculate topic table counts
        for d in range(self.D):
            for topic_idx in self.table_topic_assignments[d]:
                if 0 <= topic_idx < len(self.topic_table_counts):
                    self.topic_table_counts[topic_idx] += 1
        
        num_topics_before = len(topic_dists)
        num_topics_after = len(self.topics)
        print(f"Topics merged: {num_topics_before} → {num_topics_after}")
    
    def _print_topic_distribution(self, doc_id, iteration=None):
        """Print concise topic distribution for a document."""
        topic_counts = Counter(self.word_topic_assignments[doc_id])
        total_words = len(self.documents[doc_id])
        
        if total_words == 0:
            print(f"\n--- Document {doc_id+1} is empty. ---")
            return

        self._print_document_header(doc_id, iteration)
        
        current_topic_distributions = self.get_topic_distributions()
        if current_topic_distributions.shape[0] == 0:
            print("No topics available to describe distribution.")
            return

        self._print_topic_bars(topic_counts, total_words, current_topic_distributions)
    
    def _print_document_header(self, doc_id, iteration):
        """Print document header with optional iteration info."""
        iter_str = f" [Iteration {iteration+1}/{self.max_iter}]" if iteration is not None else ""
        print(f"\n--- Document {doc_id+1} Topic Distribution{iter_str} ---")
    
    def _print_topic_bars(self, topic_counts, total_words, topic_distributions):
        """Print topic probability bars."""
        top_topics = topic_counts.most_common(5)
        
        for topic, count in top_topics:
            if topic >= topic_distributions.shape[0]:
                print(f"Topic {topic:2d}: Invalid topic index. Count: {count}")
                continue
                
            prob = count / total_words
            topic_dist = topic_distributions[topic]
            
            if topic_dist.size == 0:
                print(f"Topic {topic:2d} (no words): {prob:.3f}")
                continue

            top_word_idx = topic_dist.argmax()
            top_word = self.index_to_word.get(top_word_idx, "N/A")
            
            bar_length = int(prob * 40)
            bar = '█' * bar_length
            print(f"Topic {topic:2d} ({top_word:>10}): {prob:.3f} {bar}")
        
        remaining_topics = len(topic_counts) - len(top_topics)
        if remaining_topics > 0:
            print(f"+ {remaining_topics} more topics with smaller probabilities")


def get_user_preprocessing_choice():
    """Ask user whether to apply Word2Vec preprocessing."""
    if not PREPROCESSING_AVAILABLE:
        print("Word2Vec preprocessing is not available (preprocessing.py not found).")
        print("Using basic preprocessing only.")
        return False
    
    print("\n" + "="*60)
    print("PREPROCESSING OPTIONS")
    print("="*60)
    print("1. Basic preprocessing (original method)")
    print("   - Tokenization, stopword removal, and basic filtering")
    print("2. Word2Vec-based preprocessing (advanced)")
    print("   - Groups semantically related words into clusters")
    print("   - May improve topic coherence and reduce vocabulary size")
    print("="*60)
    
    while True:
        choice = input("Choose preprocessing method (1 or 2): ").strip()
        if choice == "1":
            return False
        elif choice == "2":
            return True
        else:
            print("Invalid choice. Please enter 1 or 2.")


def get_preprocessing_parameters():
    """Get Word2Vec preprocessing parameters from user."""
    print("\n" + "-"*50)
    print("Word2Vec Preprocessing Parameters")
    print("-"*50)
    print("You can use default parameters or customize them.")
    
    use_defaults = input("Use default parameters? (y/n): ").strip().lower()
    
    if use_defaults in ['y', 'yes']:
        return {}
    
    params = {}
    try:
        print("\nCustom parameters (press Enter to use default):")
        
        vector_size = input("Vector size (default: 100): ").strip()
        if vector_size:
            params['vector_size'] = int(vector_size)
        
        similarity_threshold = input("Similarity threshold (default: 0.6): ").strip()
        if similarity_threshold:
            params['similarity_threshold'] = float(similarity_threshold)
        
        min_cluster_size = input("Minimum cluster size (default: 2): ").strip()
        if min_cluster_size:
            params['min_cluster_size'] = int(min_cluster_size)
        
        max_iterations = input("Max clustering iterations (default: 5): ").strip()
        if max_iterations:
            params['max_iterations'] = int(max_iterations)
        
    except ValueError:
        print("Invalid input. Using default parameters.")
        return {}
    
    return params


def get_user_postprocessing_choice():
    """Ask user whether to apply post-processing topic merging."""
    print("\n" + "="*60)
    print("POST-PROCESSING OPTIONS")
    print("="*60)
    print("1. No post-processing (keep all discovered topics)")
    print("2. Topic merging (merge similar topics based on cosine similarity)")
    print("   - Reduces redundant topics by merging highly similar ones")
    print("   - May improve topic interpretability and reduce noise")
    print("="*60)
    
    while True:
        choice = input("Choose post-processing method (1 or 2): ").strip()
        if choice == "1":
            return False, 0.75
        elif choice == "2":
            # Get similarity threshold
            threshold_input = input("Similarity threshold for merging (default: 0.75): ").strip()
            try:
                threshold = float(threshold_input) if threshold_input else 0.75
                if 0.0 <= threshold <= 1.0:
                    return True, threshold
                else:
                    print("Threshold must be between 0.0 and 1.0. Using default 0.75.")
                    return True, 0.75
            except ValueError:
                print("Invalid threshold. Using default 0.75.")
                return True, 0.75
        else:
            print("Invalid choice. Please enter 1 or 2.")


def main():
    """Main function to run HDP-LDA on document data."""
    # Setup
    nltk.download('stopwords', quiet=True)
    stop_words = set(nltk.corpus.stopwords.words('english'))
    
    # Load documents
    try:
        doc_file_path = './data/doc.txt'
        raw_documents = DocumentProcessor.load_documents(doc_file_path)
    except FileNotFoundError:
        _print_file_not_found_error(doc_file_path)
        return
    
    # Get user's preprocessing choice
    use_word2vec_preprocessing = get_user_preprocessing_choice()
    
    tokenized_docs = [
            DocumentProcessor.preprocess_document(doc, stop_words) 
            for doc in raw_documents if doc
        ]
    tokenized_docs = [doc for doc in tokenized_docs if doc]

    # Convert tokenized_docs back to raw_documents format
    tokenized_docs_as_strings = [' '.join(doc) for doc in tokenized_docs]
    
    # Apply preprocessing based on user choice
    if use_word2vec_preprocessing:
        
        # Word2Vec-based preprocessing
        print("\nApplying Word2Vec-based preprocessing...")
        
        # Get preprocessing parameters
        preprocessing_params = get_preprocessing_parameters()
        
        try:
            # Apply Word2Vec preprocessing to get clusters
            clusters = DocumentProcessor.apply_word2vec_preprocessing(
                tokenized_docs_as_strings
            )
            
            # Replace words with cluster representatives
            processed_docs, custom_word_to_index = DocumentProcessor.replace_words_with_clusters(
                tokenized_docs, clusters
            )
            
            # Initialize model with custom vocabulary
            model = HDP_LDA(alpha=1, gamma=1, eta=1, W=1000, max_iter=50)
            indexed_documents = model.initialize_vocabulary(processed_docs, custom_word_to_index)
            
        except Exception as e:
            print(f"Error in Word2Vec preprocessing: {e}")
            print("Falling back to basic preprocessing...")
            use_word2vec_preprocessing = False
    
    if not use_word2vec_preprocessing:
        # Basic preprocessing (original method)
        print("\nApplying basic preprocessing...")
        
        # Initialize model with standard vocabulary building
        model = HDP_LDA(alpha=1, gamma=1, eta=1, W=1000, max_iter=50)
        indexed_documents = model.initialize_vocabulary(tokenized_docs)
    
    # Check if we have valid documents
    if not tokenized_docs:
        print("No non-empty documents found after preprocessing. Exiting.")
        return
    
    if model.W == 0:
        print("Vocabulary is empty. Cannot run HDP-LDA. Check your documents and preprocessing.")
        return
    
    # Get user's post-processing choice
    apply_merging, similarity_threshold = get_user_postprocessing_choice()
    
    print(f"\nRunning HDP-LDA with {model.W} vocabulary terms on {len(indexed_documents)} documents...")
    
    # Run HDP-LDA with optional post-processing
    model.run(indexed_documents, apply_merging=apply_merging, similarity_threshold=similarity_threshold)
    
    # Print results
    _print_results(model, use_word2vec_preprocessing, apply_merging)


def _print_file_not_found_error(doc_file_path):
    """Print helpful error message when document file is not found."""
    print(f"Error: Document file not found at {doc_file_path}")
    print("Please create a file named 'doc.txt' in a 'data' subdirectory with your documents,")
    print("or update the 'doc_file_path' variable in the script.")
    print("Example 'data/doc.txt' content:")
    print("### DOCUMENT 1\nThis is the first document about cats and dogs.\n### DOCUMENT 2\nAnother document discussing programming and AI.")


def _print_results(model, used_word2vec_preprocessing=False, used_topic_merging=False):
    """Print model results including topics and document distributions."""
    preprocessing_method = "Word2Vec-based" if used_word2vec_preprocessing else "Basic"
    postprocessing_method = "with topic merging" if used_topic_merging else "without post-processing"
    
    print(f"\n{'='*60}")
    print(f"HDP-LDA RESULTS")
    print(f"Preprocessing: {preprocessing_method}")
    print(f"Post-processing: {postprocessing_method}")
    print(f"{'='*60}")
    
    topic_distributions = model.get_topic_distributions()
    
    print("\nTop words per topic:")
    if topic_distributions.shape[0] > 0:
        for topic_idx, topic_dist in enumerate(topic_distributions):
            if topic_dist.size == 0:
                continue
            top_word_indices = topic_dist.argsort()[-10:][::-1]
            top_words = [model.index_to_word.get(idx, "N/A") for idx in top_word_indices]
            print(f"Topic {topic_idx}: {' '.join(top_words)}")
    else:
        print("No topics were discovered.")
    
    print("\nTopic distribution for all documents:")
    for d in range(model.D):
        if d < len(model.word_topic_assignments) and model.word_topic_assignments[d]:
            model._print_topic_distribution(d)
        else:
            print(f"Document {d+1}: No topic assignments or document is empty.")
        print()


if __name__ == "__main__":
    main()