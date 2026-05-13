import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import gensim.downloader as api

class QueryExpansion:
    def __init__(self, method="fasttext"):
        
        self.method = method
        
        self.vectorizer = TfidfVectorizer(max_features=5000)
        self.doc_matrix = None
        self.vocab = None
        self.reverse_vocab = None
        
        self.ft_model = None

    def build_bipartite(self, docs):
        
        flat_docs = [" ".join([" ".join(sent) for sent in doc]) for doc in docs]
        self.doc_matrix = self.vectorizer.fit_transform(flat_docs).toarray()
        self.vocab = self.vectorizer.vocabulary_
        self.reverse_vocab = {v: k for k, v in self.vocab.items()}

    def load_fasttext(self):
        
        if self.ft_model is None:
            print("loading semantic vectors (glove/fasttext approximations)")
            self.ft_model = api.load('glove-twitter-25') # FastText alternative for rapid local execution

    def expand(self, query):
        
        flat_query_tokens = [token for sent in query for token in sent]
        
        if len(flat_query_tokens) == 0:
            return query

        expanded_tokens = set(flat_query_tokens)

        if self.method == "fasttext":
            if self.ft_model is None:
                self.load_fasttext()
            
            for token in flat_query_tokens:
                if token in self.ft_model:
                    similar_words = self.ft_model.most_similar(token, topn=2)
                    for word, score in similar_words:
                        if score > 0.7:  # Threshold to ensure quality
                            expanded_tokens.add(word)
                            
        elif self.method == "bipartite":
            if self.doc_matrix is None:
                print("warning: bipartite graph not built. returning original query. call build_bipartite(docs) first.")
                return query
                
            q_str = " ".join(flat_query_tokens)
            Q = self.vectorizer.transform([q_str]).toarray()
            
            doc_activation = np.dot(Q, self.doc_matrix.T)
            
            doc_norms = np.linalg.norm(doc_activation, axis=1, keepdims=True)
            doc_norms[doc_norms == 0] = 1
            doc_activation_norm = doc_activation / doc_norms
            
            expanded_term_weights = np.dot(doc_activation_norm, self.doc_matrix)[0]
            
            top_term_indices = expanded_term_weights.argsort()[::-1]
            added = 0
            for idx in top_term_indices:
                term = self.reverse_vocab[idx]
                if term not in expanded_tokens:
                    expanded_tokens.add(term)
                    added += 1
                if added >= 3:
                    break

        return [list(expanded_tokens)]
