import numpy as np
import matplotlib.pyplot as plt
from hdp_from_scratch import HDP_LDA, main as load_and_preprocess

def run_alpha_sensitivity_analysis(tokenized_docs, alpha_values, max_iter=5):
    """
    Run sensitivity analysis for different alpha values and monitor their effect on probabilities.
    
    Parameters:
    - tokenized_docs: List of tokenized documents
    - alpha_values: List of alpha values to test
    - max_iter: Number of iterations for each run
    """
    # Results to track
    results = {
        'alpha_values': alpha_values,
        'num_tables_per_doc': [],
        'num_topics': [],
        'new_table_probs': [],
        'log_likelihood': []
    }
    
    # Create base vocabulary once for consistency
    base_model = HDP_LDA(alpha=0.1, gamma=0.1, eta=0.1, W=1000, max_iter=1)
    indexed_documents = base_model.initialize_vocabulary(tokenized_docs)
    vocabulary_size = base_model.W
    
    print("Running alpha sensitivity analysis...")
    for alpha in alpha_values:
        print(f"Testing alpha = {alpha}")
        
        # Initialize model with current alpha value
        model = HDP_LDA(alpha=alpha, gamma=0.1, eta=0.1, W=vocabulary_size, max_iter=max_iter)
        model.vocabulary = base_model.vocabulary
        model.word_to_index = base_model.word_to_index
        model.index_to_word = base_model.index_to_word
        model.W = vocabulary_size
        
        # Before running the full model, let's capture how alpha affects new table probabilities
        # by creating a monitoring class that inherits from HDP_LDA
        class MonitoredHDP(HDP_LDA):
            def __init__(self, parent_model):
                self.__dict__ = parent_model.__dict__.copy()
                self.new_table_probs = []
            
            def _compute_new_table_probability(self, d, word):
                # First calculate without alpha scaling to see the base probability
                base_prob = super()._compute_new_table_probability(d, word) / self.alpha
                # Then with alpha scaling
                scaled_prob = base_prob * self.alpha
                self.new_table_probs.append((base_prob, scaled_prob))
                return scaled_prob
        
        # Create monitored version
        monitored_model = MonitoredHDP(model)
        
        # Run with monitored probabilities
        monitored_model.run(indexed_documents)
        
        # Collect results
        avg_new_table_prob = np.mean([p[1] for p in monitored_model.new_table_probs])
        avg_tables_per_doc = np.mean([len(tables) for tables in monitored_model.table_topic_assignments])
        final_num_topics = monitored_model.metrics['num_topics'][-1]
        final_ll = monitored_model.metrics['log_likelihood'][-1]
        
        # Store results
        results['new_table_probs'].append(avg_new_table_prob)
        results['num_tables_per_doc'].append(avg_tables_per_doc)
        results['num_topics'].append(final_num_topics)
        results['log_likelihood'].append(final_ll)
    
    # Visualize results
    plt.figure(figsize=(15, 10))
    
    # Plot 1: New table probabilities vs alpha (log scale)
    plt.subplot(2, 2, 1)
    plt.plot(alpha_values, results['new_table_probs'], 'bo-', linewidth=2)
    plt.title('New Table Probability vs Alpha (log scale)')
    plt.xlabel('Alpha')
    plt.ylabel('Average New Table Probability')
    plt.yscale('log')  # Set y-axis to logarithmic scale
    plt.xscale('log')  # Also use log scale for alpha values
    plt.grid(True, alpha=0.3, which='both')  # Show grid lines for both major and minor ticks
    
    # Plot 2: Number of tables vs alpha (log scale)
    plt.subplot(2, 2, 2)
    plt.plot(alpha_values, results['num_tables_per_doc'], 'go-', linewidth=2)
    plt.title('Number of Tables vs Alpha (log scale)')
    plt.xlabel('Alpha')
    plt.ylabel('Average Tables per Document')
    plt.yscale('log')  # Set y-axis to logarithmic scale
    plt.xscale('log')  # Also use log scale for alpha values
    plt.grid(True, alpha=0.3, which='both')
    
    # Plot 3: Number of topics vs alpha (log scale)
    plt.subplot(2, 2, 3)
    plt.plot(alpha_values, results['num_topics'], 'ro-', linewidth=2)
    plt.title('Number of Topics vs Alpha (log scale)')
    plt.xlabel('Alpha')
    plt.ylabel('Number of Topics')
    plt.yscale('log')  # Set y-axis to logarithmic scale
    plt.xscale('log')  # Also use log scale for alpha values
    plt.grid(True, alpha=0.3, which='both')
    
    # Plot 4: Log-likelihood vs alpha
    plt.subplot(2, 2, 4)
    plt.plot(alpha_values, results['log_likelihood'], 'mo-', linewidth=2)
    plt.title('Log-Likelihood vs Alpha')
    plt.xlabel('Alpha')
    plt.ylabel('Log-Likelihood')
    plt.xscale('log')  # Only x-axis uses log scale here
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('alpha_sensitivity.png')
    plt.show()
    print(f"Alpha sensitivity analysis saved to 'alpha_sensitivity.png'")
    
    return results

import numpy as np
import matplotlib.pyplot as plt
import re
import nltk
from hdp_from_scratch import HDP_LDA

def load_and_preprocess_documents():
    """Load and preprocess documents directly, without using the main function."""
    # Download stopwords if needed
    nltk.download('stopwords', quiet=True)
    stop_words = set(nltk.corpus.stopwords.words('english'))
    
    # Load documents from doc.txt
    def load_documents(file_path):
        with open(file_path, 'r', encoding='utf-8') as file:
            content = file.read()
        
        # Split content by document headers
        doc_pattern = r'### DOCUMENT \d+\n(.*?)(?=### DOCUMENT \d+|\Z)'
        documents = re.findall(doc_pattern, content, re.DOTALL)
        
        # Clean up the documents (remove extra whitespace)
        documents = [doc.strip() for doc in documents]
        
        return documents
    
    # Preprocess documents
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

    print("Loading and preprocessing documents...")
    doc_file_path = './data/doc.txt'
    raw_documents = load_documents(doc_file_path)
    print(f"Loaded {len(raw_documents)} documents from {doc_file_path}")
    
    tokenized_docs = [preprocess(doc) for doc in raw_documents]
    return raw_documents, tokenized_docs

# Update the main block to use our new function
if __name__ == "__main__":
    # Get preprocessed documents directly
    _, tokenized_docs = load_and_preprocess_documents()
    
    # Run sensitivity analysis with different alpha values
    alpha_values = [0.0001, 0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0]
    results = run_alpha_sensitivity_analysis(tokenized_docs, alpha_values)