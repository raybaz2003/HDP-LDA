"""
Preprocessing module for text processing and word clustering.

This module provides functionality for:
- Text preprocessing and tokenization
- Word2Vec model training
- Word clustering based on semantic and morphological similarity
"""

from .preprocessing import (
    # Main functions
    preprocess,
    cluster_words,
    create_similarity_matrix,
    get_word_root_similarity,
    string_similarity,
    filter_clusters,
    
    # Pre-trained model and data
    model,
    clusters,
    documents,
    tokenized_docs,
    
    # Parameters
    VECTOR_SIZE,
    WINDOW_SIZE,
    MIN_COUNT,
    SIMILARITY_THRESHOLD,
    PREFIX_SIMILARITY_WEIGHT,
    SEQUENCE_SIMILARITY_WEIGHT,
    MIN_CLUSTER_SIZE,
    MAX_ITERATIONS,
    
    # NLTK components
    lemmatizer,
    stop_words
)

__all__ = [
    'preprocess',
    'cluster_words',
    'create_similarity_matrix',
    'get_word_root_similarity',
    'string_similarity',
    'filter_clusters',
    'model',
    'clusters',
    'documents',
    'tokenized_docs',
    'VECTOR_SIZE',
    'WINDOW_SIZE',
    'MIN_COUNT',
    'SIMILARITY_THRESHOLD',
    'PREFIX_SIMILARITY_WEIGHT',
    'SEQUENCE_SIMILARITY_WEIGHT',
    'MIN_CLUSTER_SIZE',
    'MAX_ITERATIONS',
    'lemmatizer',
    'stop_words'
]