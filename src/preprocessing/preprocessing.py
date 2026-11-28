import re
import nltk
from nltk.corpus import stopwords
from nltk.corpus import wordnet as wn

class WordPreprocessor:
    """A class for clustering words based on their grammatical roots."""
    
    def __init__(self, min_cluster_size=2):
        """
        Initialize the WordPreprocessor.
        
        Args:
            min_cluster_size (int): Minimum words per cluster
        """
        # Download required NLTK resources
        resources = ['punkt', 'stopwords', 'wordnet']
        for resource in resources:
            try:
                nltk.download(resource, quiet=True)
            except:
                print(f"Warning: Could not download NLTK resource: {resource}")
        
        self.stop_words = set(stopwords.words('english'))
        self.min_cluster_size = min_cluster_size
        self.clusters = {}
    
    def preprocess_text(self, text):
        """Preprocess a single text document."""
        text = text.lower() # Convert to lowercase
        text = re.sub(r'\W+', ' ', text) # Remove spaces and punctuation
        tokens = nltk.word_tokenize(text) # Tokenize text
        tokens = [w for w in tokens if w not in self.stop_words and w.isalpha()] # Remove stopwords and non-alphabetic tokens
        return tokens
    
    def get_word_root_similarity(self, word1, word2):
        """Calculate root similarity between two words using WordNet."""
        # Get all synsets for both words
        synsets1 = wn.synsets(word1)
        synsets2 = wn.synsets(word2)
        
        if not synsets1 or not synsets2:
            # If words not in WordNet, fall back to string prefix matching
            min_len = min(len(word1), len(word2))
            if min_len >= 4:  # Only consider words of 4+ characters
                common_prefix = 0
                for i in range(min_len):
                    if word1[i] != word2[i]:
                        break
                    common_prefix += 1
                if common_prefix >= 4:  # Require 4+ character match
                    # Ensure high string similarity for verb-like words
                    if word1.endswith('ing') or word2.endswith('ing'):
                        return self.string_similarity(word1, word2) > 0.8
                    return 0.9
            return 0.0
        
        # Get all lemmas (root forms)
        lemmas1 = set([lemma.name() for synset in synsets1 for lemma in synset.lemmas()])
        lemmas2 = set([lemma.name() for synset in synsets2 for lemma in synset.lemmas()])
        
        # Check for shared lemmas
        if lemmas1 & lemmas2:  # Set intersection
            return 1.0
        
        # For verbs, be more strict about relationships
        verb_synsets1 = [s for s in synsets1 if s.pos() == 'v']
        verb_synsets2 = [s for s in synsets2 if s.pos() == 'v']
        if verb_synsets1 and verb_synsets2:
            # Only allow verb relationships if they share a very similar form
            # and have the same first 4 characters
            if (self.string_similarity(word1, word2) > 0.8 and
                word1[:4] == word2[:4]):
                return 0.9
            return 0.0
            
        # Check for derivationally related forms (for non-verbs)
        for lemma1 in lemmas1:
            for l1 in wn.lemmas(lemma1):
                related_forms = set(l2.name() for l2 in l1.derivationally_related_forms())
                if related_forms & lemmas2:  # Set intersection
                    # Additional check for string similarity to prevent false positives
                    if self.string_similarity(word1, word2) > 0.5:
                        return 0.9
            
        return 0.0
    
    def string_similarity(self, word1, word2):
        """Calculate string similarity between two words."""
        min_len = min(len(word1), len(word2))
        if min_len == 0:
            return 0.0
        
        # Count matching characters
        matches = 0
        for i in range(min_len):
            if word1[i] == word2[i]:
                matches += 1
        
        # Calculate similarity ratio
        return matches / max(len(word1), len(word2))
    
    def cluster_words(self, words):
        """Cluster words sequentially based on shared roots."""
        clusters = {}
        cluster_count = 0
        
        # Handle first word
        if words:
            clusters[f"cluster_{cluster_count}"] = [words[0]]
            cluster_count += 1
        
        # Process remaining words
        for word in words[1:]:
            found_cluster = False
            
            # Compare with one representative word from each existing cluster
            for cluster_id, cluster_words in clusters.items():
                # Compare with first word in cluster (as representative)
                if self.get_word_root_similarity(word, cluster_words[0]) > 0:
                    # Add to existing cluster if root match found
                    clusters[cluster_id].append(word)
                    found_cluster = True
                    break
            
            # Create new cluster if no root match found
            if not found_cluster:
                clusters[f"cluster_{cluster_count}"] = [word]
                cluster_count += 1
        
        # Filter out single-word clusters
        self.clusters = {k: v for k, v in clusters.items() 
                        if len(v) >= self.min_cluster_size}
        return self.clusters
    
    def process_documents(self, documents):
        """Process documents and cluster words."""
        # Preprocess documents
        all_words = []
        for doc in documents:
            all_words.extend(self.preprocess_text(doc))
        
        # Get unique words
        unique_words = list(set(all_words))
        
        # Cluster words
        return self.cluster_words(unique_words)
    
    def print_results(self):
        """Print clustering results."""
        if not self.clusters:
            print("No clusters found. Run process_documents() first.")
            return
            
        print("\nWords in each cluster:")
        for cluster, words in sorted(self.clusters.items()):
            if len(words) >= self.min_cluster_size:
                print(f"\n{cluster}:")
                print(", ".join(sorted(words)))


def main():
    """Example usage of the WordPreprocessor class."""
    # Example documents
    documents = [
        "The warrior fought bravely in ancient battles.",
        "Modern warfare requires strategic planning.",
        "Warriors throughout history used different weapons.",
        "The warship patrolled the dangerous waters.",
        "The cook prepared an amazing meal.",
        "Cooking requires patience and practice.",
        "The cookware needs proper maintenance.",
        "Professional cooks train for many years.",
        "The teacher explained the complex topic.",
        "Teaching methods have evolved over time.",
        "She teaches mathematics at the university.",
        "The teachings of ancient philosophers endure.",
        "The builder constructed the new house.",
        "Building techniques improve with technology.",
        "The buildings downtown are very tall.",
        "Ancient builders created lasting monuments.",
        "The writer published her first novel.",
        "Writing requires dedication and practice.",
        "Written documents preserve our history.",
        "Writers gather inspiration from life.",
        "The artist painted beautiful landscapes.",
        "Artistic expression takes many forms.",
        "Artworks from different cultures inspire.",
        "Artisans craft unique pieces by hand."
    ]
    
    # Initialize preprocessor
    preprocessor = WordPreprocessor()
    
    # Process documents
    results = preprocessor.process_documents(documents)
    
    # Print results
    preprocessor.print_results()


if __name__ == "__main__":
    main()