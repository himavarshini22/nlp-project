import os
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from retrievers.base_retriever import BaseRetriever

class GATRetriever(BaseRetriever):
    """
    Classical Bipartite Graph Retriever (replaces Neural GAT).
    Uses Spreading Activation / Random Walk across the Term-Document bipartite graph
    to implicitly force Query Expansion.
    """
    def __init__(self, config):
        # alpha controls how much weight to give the original query vs expanded terms
        self.alpha = config.get("alpha", 0.8) 
        self.vectorizer = TfidfVectorizer(max_features=5000)
        self.docIDs = None
        self.doc_matrix = None

    def _flatten_docs(self, docs):
        return [" ".join([" ".join(sent) for sent in doc]) for doc in docs]

    def train(self, docs, docIDs):
        pass # No training needed for classical graph propagation

    def build_index(self, docs, docIDs):
        flat_docs = self._flatten_docs(docs)
        # Bipartite Adjacency: Documents x Terms
        self.doc_matrix = self.vectorizer.fit_transform(flat_docs).toarray()
        self.docIDs = docIDs

    def rank(self, queries):
        flat_queries = self._flatten_docs(queries)
        
        # Initial Term Activations from Queries (Q: queries x terms)
        Q = self.vectorizer.transform(flat_queries).toarray()
        
        # --- Bipartite Graph Spreading Activation (Implicit Query Expansion) ---
        
        # Step 1: Terms -> Docs (Find initially relevant documents via dot product)
        # doc_activation shape: (queries, docs)
        doc_activation = np.dot(Q, self.doc_matrix.T)
        
        # Step 2: Docs -> Terms (Expand query by finding terms present in those relevant docs)
        # Note: we normalize doc_activation to avoid popular docs overwhelmingly dominating
        doc_norms = np.linalg.norm(doc_activation, axis=1, keepdims=True)
        doc_norms[doc_norms == 0] = 1
        doc_activation_norm = doc_activation / doc_norms
        
        # expanded_terms shape: (queries, terms)
        expanded_terms = np.dot(doc_activation_norm, self.doc_matrix)
        
        # Step 3: Combine original query terms with expanded graph terms (Random Walk restart logic)
        Q_final = (self.alpha * Q) + ((1 - self.alpha) * expanded_terms)
        
        # Step 4: Final Ranking: Match expanded query against the documents
        sim_matrix = cosine_similarity(Q_final, self.doc_matrix)
        
        result = []
        for i in range(len(queries)):
            doc_scores = [{"docID": self.docIDs[j], "score": float(sim_matrix[i][j])} for j in range(len(self.docIDs))]
            doc_scores = sorted(doc_scores, key=lambda x: x["score"], reverse=True)
            result.append([doc["docID"] for doc in doc_scores])
        return result
