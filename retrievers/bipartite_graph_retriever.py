import torch
import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from retrievers.base_retriever import BaseRetriever

class BipartiteGraphRetriever(BaseRetriever):
    def __init__(self, config):
        self.alpha = config.get("alpha", 0.8) 
        self.max_iter = config.get("max_iter", 2)
        self.vectorizer = TfidfVectorizer(max_features=5000)
        self.docIDs = None
        self.num_docs = 0
        self.num_terms = 0
        self.adj_tensor = None

    def flatten_docs(self, docs):
        return [" ".join([" ".join(sent) for sent in doc]) for doc in docs]

    def train(self, docs):
        # Classical bipartite graph requires no explicit training phase, 
        # as edges are derived directly from the TF-IDF matrix.
        pass

    def build_index(self, docs, docIDs):
        flat_docs = self.flatten_docs(docs)
        
        # 1. Extract terms and get TF-IDF doc-term matrix A
        A = self.vectorizer.fit_transform(flat_docs)
        self.num_docs, self.num_terms = A.shape
        self.docIDs = docIDs
        
        # 2. Create the bipartite graph adjacency matrix M
        # Nodes: 0 to num_docs-1 are Documents, num_docs to num_docs+num_terms-1 are Terms
        # M = [0   A ]
        #     [A^T 0 ]
        M = sp.bmat([[sp.csr_matrix((self.num_docs, self.num_docs)), A], 
                     [A.transpose(), sp.csr_matrix((self.num_terms, self.num_terms))]])
        
        # 3. Convert to PyTorch sparse tensor to propagate information 
        M = M.tocoo()
        indices = torch.from_numpy(np.vstack((M.row, M.col)).astype(np.int64))
        values = torch.from_numpy(M.data.astype(np.float32))
        shape = torch.Size(M.shape)
        
        self.adj_tensor = torch.sparse_coo_tensor(indices, values, shape)

    def rank(self, queries):
        flat_queries = self.flatten_docs(queries)
        Q = self.vectorizer.transform(flat_queries).toarray()
        
        Q_tensor = torch.tensor(Q, dtype=torch.float32)
        num_queries = Q_tensor.shape[0]
        
        # Initial activations: only query terms are activated
        v0_docs = torch.zeros((self.num_docs, num_queries), dtype=torch.float32)
        v0_terms = Q_tensor.T # Shape: (num_terms, num_queries)
        
        v0 = torch.cat([v0_docs, v0_terms], dim=0)
        
        # Normalize initial activations to prevent scaling issues
        col_norms = torch.norm(v0, p=2, dim=0, keepdim=True)
        col_norms[col_norms == 0] = 1.0
        v0 = v0 / col_norms
        
        v = v0.clone()
        
        # Classical Graph Propagation (Spreading Activation / Random Walk)
        # We propagate information through the bipartite graph edges
        for _ in range(self.max_iter):
            # Propagate activations: Docs activate Terms, Terms activate Docs
            v_next = torch.sparse.mm(self.adj_tensor, v)
            
            # Normalize to keep values stable (similar to random walk probabilities)
            col_norms = torch.norm(v_next, p=2, dim=0, keepdim=True)
            col_norms[col_norms == 0] = 1.0
            v_next = v_next / col_norms
            
            # Restart mechanism: inject original query to maintain focus
            v = self.alpha * v0 + (1 - self.alpha) * v_next
            
        # The final document scores are the activation levels of the document nodes
        doc_activations = v[:self.num_docs, :] # Shape: (num_docs, num_queries)
        doc_activations = doc_activations.T.numpy() # Shape: (num_queries, num_docs)
        
        result = []
        for i in range(num_queries):
            doc_scores = [{"docID": self.docIDs[j], "score": float(doc_activations[i][j])} for j in range(self.num_docs)]
            doc_scores = sorted(doc_scores, key=lambda x: x["score"], reverse=True)
            result.append([doc["docID"] for doc in doc_scores])
            
        return result
