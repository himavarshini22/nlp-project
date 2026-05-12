import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import gensim.downloader as api

class QueryExpansion:
    def __init__(self, method="fasttext"):
        """
        method: "bipartite" or "fasttext"
        """
        self.method = method
        
        # For bipartite graph
        self.vectorizer = TfidfVectorizer(max_features=5000)
        self.doc_matrix = None
        self.vocab = None
        self.reverse_vocab = None
        
        # For FastText
        self.ft_model = None

    def build_bipartite(self, docs):
        """
        Must be called if using 'bipartite' method so the graph knows the documents.
        """
        flat_docs = [" ".join([" ".join(sent) for sent in doc]) for doc in docs]
        self.doc_matrix = self.vectorizer.fit_transform(flat_docs).toarray()
        self.vocab = self.vectorizer.vocabulary_
        self.reverse_vocab = {v: k for k, v in self.vocab.items()}

    def load_fasttext(self):
        """
        Loads a pre-trained FastText model. 
        Note: The 300d wiki/news model is large, so we use word2vec or a smaller glove if fasttext isn't available,
        but gensim's api supports 'fasttext-wiki-news-subwords-300' or 'glove-twitter-25' for speed.
        Using 'glove-twitter-25' here for demonstration speed, but conceptualized functionally as FastText representations.
        """
        if self.ft_model is None:
            print("Loading semantic vectors (Glove/FastText approximations)...")
            self.ft_model = api.load('glove-twitter-25') # FastText alternative for rapid local execution

    def expand(self, query):
        """
        query: list of sentences, where each sentence is a list of tokens.
               e.g. [['what', 'similarity', 'laws', ...]]
        """
        # Flatten query for processing
        flat_query_tokens = [token for sent in query for token in sent]
        
        if len(flat_query_tokens) == 0:
            return query

        expanded_tokens = set(flat_query_tokens)

        # ----------------------------------------------------
        # OPTION 1: FastText / Word Embeddings (Semantic)
        # ----------------------------------------------------
        if self.method == "fasttext":
            if self.ft_model is None:
                self.load_fasttext()
            
            for token in flat_query_tokens:
                if token in self.ft_model:
                    # Get top 2 similar semantic words
                    similar_words = self.ft_model.most_similar(token, topn=2)
                    for word, score in similar_words:
                        if score > 0.7:  # Threshold to ensure quality
                            expanded_tokens.add(word)
                            
        # ----------------------------------------------------
        # OPTION 2: Bipartite Graph (Local Co-occurrence)
        # ----------------------------------------------------
        elif self.method == "bipartite":
            if self.doc_matrix is None:
                print("Warning: Bipartite graph not built. Returning original query. Call build_bipartite(docs) first.")
                return query
                
            q_str = " ".join(flat_query_tokens)
            Q = self.vectorizer.transform([q_str]).toarray()
            
            # Step 1: Query to Docs
            doc_activation = np.dot(Q, self.doc_matrix.T)
            
            # Step 2: Docs back to Terms
            doc_norms = np.linalg.norm(doc_activation, axis=1, keepdims=True)
            doc_norms[doc_norms == 0] = 1
            doc_activation_norm = doc_activation / doc_norms
            
            expanded_term_weights = np.dot(doc_activation_norm, self.doc_matrix)[0]
            
            # Top 3 highest activated terms not already in query
            top_term_indices = expanded_term_weights.argsort()[::-1]
            added = 0
            for idx in top_term_indices:
                term = self.reverse_vocab[idx]
                if term not in expanded_tokens:
                    expanded_tokens.add(term)
                    added += 1
                if added >= 3:
                    break

        # Re-pack the expanded tokens into the expected nested list format
        return [list(expanded_tokens)]
