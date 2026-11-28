import random
from collections import Counter
import re
import nltk
import numpy as np
import matplotlib.pyplot as plt
from src.Anim import HDPAnimation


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


class TopicManager:
    """Manages topic-related operations in HDP-LDA."""
    
    @staticmethod
    def create_new_topic(topics, topic_word_counts, vocab_size, eta):
        """Create a new topic and expand topic_word_counts matrix."""
        topics.append(np.random.dirichlet(np.ones(vocab_size) * eta))
        new_row = np.zeros((1, vocab_size), dtype=int)
        return np.vstack([topic_word_counts, new_row])
    
    @staticmethod
    def expand_topic_word_counts_if_needed(topic_word_counts, required_topics, vocab_size):
        """Expand topic_word_counts matrix to accommodate new topics."""
        current_topics = topic_word_counts.shape[0]
        if current_topics < required_topics:
            additional_rows = required_topics - current_topics
            new_rows = np.zeros((additional_rows, vocab_size), dtype=int)
            return np.vstack([topic_word_counts, new_rows])
        return topic_word_counts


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
    a topic model designed for text documents with animation support.
    """
    
    def __init__(self, alpha, gamma, eta, W, max_iter):
        """Initialize the HDP-LDA model with hyperparameters."""
        self.alpha = alpha
        self.gamma = gamma
        self.eta = eta
        self.W = W
        self.max_iter = max_iter
        
        # Core data structures
        self.D = None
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
        self.topic_manager = TopicManager()
        self.count_manager = CountManager()
        
        # Add metrics tracking for convergence and animation
        self.metrics = {
            'log_likelihood': [],
            'num_topics': [],
            'history_doc_topic_counts': []
        }
        
        self.topic_word_counts_history = []  # To store history for animation
    
    @property
    def vocabulary(self):
        return self.vocab_manager.vocabulary
    
    @property
    def word_to_index(self):
        return self.vocab_manager.word_to_index
    
    @property
    def index_to_word(self):
        return self.vocab_manager.index_to_word
    
    def initialize_vocabulary(self, raw_documents):
        """Initialize vocabulary and convert documents to word indices."""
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
    
    def run(self, documents, update_callback=None):
        """Run the HDP-LDA algorithm on the given documents."""
        self._initialize_model(documents)
        self._initialize_assignments()
        self._initialize_caches()
        self._gibbs_sampling(update_callback)
    
    def _initialize_model(self, documents):
        """Initialize model with documents and empty data structures."""
        self.D = len(documents)
        self.documents = documents
        self.topics = []
        self.topic_word_counts = np.zeros((0, self.W), dtype=int)
        
        # Initialize empty assignment lists
        self.word_topic_assignments = [[] for _ in range(self.D)]
        self.word_table_assignments = [[] for _ in range(self.D)]
        self.table_topic_assignments = [[] for _ in range(self.D)]
        self.table_counts = [[] for _ in range(self.D)]
    
    def _initialize_caches(self):
        """Initialize performance caches."""
        self.topic_table_counts = np.zeros(len(self.topics), dtype=int)
        self.topic_word_sums = np.zeros(len(self.topics), dtype=int)
        self.total_tables_cache = 0
        
        # Populate caches
        for d in range(self.D):
            self.total_tables_cache += len(self.table_topic_assignments[d])
            for topic_idx in self.table_topic_assignments[d]:
                self.topic_table_counts[topic_idx] += 1
        
        if len(self.topics) > 0:
            self.topic_word_sums = self.topic_word_counts.sum(axis=1)
    
    def _update_caches_for_new_topic(self):
        """Update caches when a new topic is created."""
        self.topic_table_counts = np.append(self.topic_table_counts, 0)
        self.topic_word_sums = np.append(self.topic_word_sums, 0)
    
    def _initialize_assignments(self):
        """Initialize random assignments for all words in all documents."""
        for d in range(self.D):
            self._initialize_document_assignments(d)
    
    def _initialize_document_assignments(self, doc_idx):
        """Initialize assignments for a single document."""
        doc = self.documents[doc_idx]
        doc_table_assignments = []
        doc_topic_assignments = []
        doc_table_to_topic = []
        doc_table_counts = []
        
        for word_idx in doc:
            table_idx, topic_idx = self._assign_word_to_table_and_topic(
                doc_table_to_topic, word_idx
            )
            
            # Update document-level structures
            doc_table_assignments.append(table_idx)
            doc_topic_assignments.append(topic_idx)
            
            # Update table counts
            if table_idx == len(doc_table_counts):
                doc_table_counts.append(1)
            else:
                doc_table_counts[table_idx] += 1
            
            # Update global topic-word counts
            self._ensure_topic_exists(topic_idx)
            self.count_manager.increment_topic_word_count(
                self.topic_word_counts, topic_idx, word_idx
            )
        
        # Store document assignments
        self.word_table_assignments[doc_idx] = doc_table_assignments
        self.word_topic_assignments[doc_idx] = doc_topic_assignments
        self.table_topic_assignments[doc_idx] = doc_table_to_topic
        self.table_counts[doc_idx] = doc_table_counts
    
    def _assign_word_to_table_and_topic(self, table_to_topic, word_idx):
        """Assign word to a table and corresponding topic during initialization."""
        # Choose table (new or existing)
        table_idx = np.random.choice(range(len(table_to_topic) + 1))
        
        if table_idx == len(table_to_topic):  # New table
            topic_idx = self._create_new_topic()
            table_to_topic.append(topic_idx)
        else:  # Existing table
            topic_idx = table_to_topic[table_idx]
        
        return table_idx, topic_idx
    
    def _create_new_topic(self):
        """Create a new global topic."""
        topic_idx = len(self.topics)
        self.topics.append(np.random.dirichlet(np.ones(self.W) * self.eta))
        
        # Expand topic_word_counts matrix
        self.topic_word_counts = self.topic_manager.expand_topic_word_counts_if_needed(
            self.topic_word_counts, topic_idx + 1, self.W
        )
        
        return topic_idx
    
    def _ensure_topic_exists(self, topic_idx):
        """Ensure topic exists in topic_word_counts matrix."""
        self.topic_word_counts = self.topic_manager.expand_topic_word_counts_if_needed(
            self.topic_word_counts, topic_idx + 1, self.W
        )
    
    def _gibbs_sampling(self, update_callback=None):
        """Perform Gibbs sampling to update assignments."""
        for iteration in range(self.max_iter):
            self._perform_sampling_iteration()
            
            # Calculate and store metrics for convergence tracking
            self._calculate_metrics(iteration)
            
            # Store a deep copy of the current topic_word_counts for animation
            if self.topic_word_counts.ndim == 2 and self.topic_word_counts.shape[0] > 0:
                current_counts_copy = np.copy(self.topic_word_counts)
            elif self.topic_word_counts.ndim == 1 and self.W > 0:
                current_counts_copy = np.copy(self.topic_word_counts).reshape(1, self.W)
            else:
                current_counts_copy = np.zeros((0, self.W), dtype=int)
            self.topic_word_counts_history.append(current_counts_copy)

            # Call the update_callback if provided
            if update_callback:
                doc_topic_counts_snapshot = [Counter(self.word_topic_assignments[doc_idx]) for doc_idx in range(self.D)]
                # Ensure current_counts_copy is 2D for the callback
                if current_counts_copy.ndim == 1 and self.W > 0:
                    twc_for_callback = current_counts_copy.reshape(1, self.W)
                elif current_counts_copy.ndim == 0 and self.W > 0:
                    twc_for_callback = np.zeros((0, self.W), dtype=int)
                else:
                    twc_for_callback = current_counts_copy
                update_callback(iteration, twc_for_callback, doc_topic_counts_snapshot, self.D, self.max_iter)

            # Print iteration info every iteration for real-time feedback
            self._print_iteration_info(iteration)
        
        self._plot_convergence()
    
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
        table_probs = self._compute_table_probabilities_optimized(doc_idx, word_idx)
        
        # Step 3: Sample new table
        new_table_idx = np.random.choice(len(table_probs), p=table_probs)
        
        # Step 4: Determine topic for the table
        new_topic_idx = self._get_topic_for_table(doc_idx, new_table_idx, word_idx)
        
        # Step 5: Update assignments and counts
        self._update_assignments_and_counts(doc_idx, word_pos, word_idx, new_table_idx, new_topic_idx)
    
    def _compute_table_probabilities_optimized(self, doc_idx, word_idx):
        """OPTIMIZED: Compute probabilities for existing and new tables using cached values."""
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
        print(f"Iteration {iteration+1}/{self.max_iter} - Active Topics: {num_active_topics}", flush=True)
        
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
            self._handle_empty_table_optimized(doc_idx, word_pos, current_table, current_topic)
        else:
            self.word_table_assignments[doc_idx][word_pos] = None
        
        return current_table, current_topic
    
    def _handle_empty_table_optimized(self, doc_idx, word_pos, table_idx, topic_idx):
        """OPTIMIZED: Handle removal of empty table with cache updates."""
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
        
        # Create new topic if needed
        if new_topic_idx == len(self.topics):
            self.topic_word_counts = self.topic_manager.create_new_topic(
                self.topics, self.topic_word_counts, self.W, self.eta
            )
            self._update_caches_for_new_topic()
        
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
    
    def _calculate_metrics(self, iteration):
        """Calculate and store metrics for convergence tracking."""
        # Number of active topics
        num_topics = np.sum(self.topic_word_sums > 0) if len(self.topic_word_sums) > 0 else 0
        self.metrics['num_topics'].append(num_topics)
        
        # Approximate log-likelihood
        log_likelihood = 0
        for d in range(self.D):
            for n, word in enumerate(self.documents[d]):
                if n < len(self.word_topic_assignments[d]):
                    topic = self.word_topic_assignments[d][n]
                    if topic < self.topic_word_counts.shape[0]:
                        prob = (self.topic_word_counts[topic, word] + self.eta) / \
                               (np.sum(self.topic_word_counts[topic]) + self.W * self.eta)
                        log_likelihood += np.log(max(prob, 1e-10))  # Avoid log(0)
                
        self.metrics['log_likelihood'].append(log_likelihood)

        # Record document-topic counts for this iteration
        current_doc_topic_counts = [
            Counter(self.word_topic_assignments[d]) for d in range(self.D)
        ]
        self.metrics['history_doc_topic_counts'].append(current_doc_topic_counts)
    
    def _plot_convergence(self):
        """Plot convergence metrics."""
        plt.figure(figsize=(12, 5))
        
        # Plot log-likelihood
        plt.subplot(1, 2, 1)
        plt.plot(self.metrics['log_likelihood'], 'b-')
        plt.title('Log-Likelihood Convergence')
        plt.xlabel('Iteration')
        plt.ylabel('Log-Likelihood')
        plt.grid(True, alpha=0.3)
        
        # Plot number of topics
        plt.subplot(1, 2, 2)
        plt.plot(self.metrics['num_topics'], 'r-')
        plt.title('Number of Active Topics')
        plt.xlabel('Iteration')
        plt.ylabel('Active Topics')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('hdp_lda_convergence.png')
        plt.show()
        print(f"Convergence plots saved to 'hdp_lda_convergence.png'")
    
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