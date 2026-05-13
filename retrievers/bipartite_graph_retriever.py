import os
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from retrievers.base_retriever import BaseRetriever

class BipartiteGraphRetriever(BaseRetriever):
    
    def __init__(self, config):
        self.alpha = config.get("alpha", 0.8) 
        self.vectorizer = TfidfVectorizer(max_features=5000)
        self.docIDs = None
        self.doc_matrix = None

    def flatten_docs(self, docs):
        return [" ".join([" ".join(sent) for sent in doc]) for doc in docs]

    def train(self, docs, docIDs):
        pass # No training needed for classical graph propagation

    def build_index(self, docs, docIDs):
        flat_docs = self.flatten_docs(docs)
        self.doc_matrix = self.vectorizer.fit_transform(flat_docs).toarray()
        self.docIDs = docIDs

    def rank(self, queries):
        flat_queries = self.flatten_docs(queries)
        
        Q = self.vectorizer.transform(flat_queries).toarray()
        
        
        doc_activation = np.dot(Q, self.doc_matrix.T)
        
        doc_norms = np.linalg.norm(doc_activation, axis=1, keepdims=True)
        doc_norms[doc_norms == 0] = 1
        doc_activation_norm = doc_activation / doc_norms
        
        expanded_terms = np.dot(doc_activation_norm, self.doc_matrix)
        
        Q_final = (self.alpha * Q) + ((1 - self.alpha) * expanded_terms)
        
        sim_matrix = cosine_similarity(Q_final, self.doc_matrix)
        
        result = []
        for i in range(len(queries)):
            doc_scores = [{"docID": self.docIDs[j], "score": float(sim_matrix[i][j])} for j in range(len(self.docIDs))]
            doc_scores = sorted(doc_scores, key=lambda x: x["score"], reverse=True)
            result.append([doc["docID"] for doc in doc_scores])
        return result
