import numpy as np
import pickle
import os
from collections import Counter
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import Normalizer

from models.base_retriever import BaseRetriever


class LSARetriever(BaseRetriever):

    def __init__(self, components=100):
        self.components  = components   # number of latent topics (k)
        self.vectorizer  = None         # stores index + term_to_idx
        self.svd         = None         # fitted TruncatedSVD
        self.normalizer  = None         # fitted Normalizer
        self.doc_vectors = None         # normalized LSA doc matrix (num_docs x k)
        self.docIDs      = None         # list of document IDs

    def build_index(self, docs, docIDs):
        """
        Build LSA index from preprocessed documents.
        1. Build TF-IDF term-document matrix
        2. Apply Truncated SVD to get latent topic space
        3. Normalize document vectors
        """

        self.docIDs = docIDs
        num_docs = len(docIDs)

        # ── Step 1: Build inverted index ────────────────────────────────
        index = {}
        for i, doc in enumerate(docs):
            curr_docID = docIDs[i]
            tokens = []
            for sentence in doc:
                tokens.extend(sentence)   # flatten sentences → tokens

            for t in tokens:
                if t not in index:
                    index[t] = {curr_docID: 1}
                else:
                    if curr_docID not in index[t]:
                        index[t][curr_docID] = 1
                    else:
                        index[t][curr_docID] += 1

        # ── Step 2: Build TF-IDF matrix (num_terms x num_docs) ──────────
        terms       = list(index.keys())
        num_terms   = len(terms)
        term_to_idx = {term: i for i, term in enumerate(terms)}

        D = np.zeros((num_terms, num_docs))

        for term, posting in index.items():
            i   = term_to_idx[term]
            df  = len(posting)
            idf = np.log(num_docs / df)
            for j, d_id in enumerate(docIDs):
                tf       = posting.get(d_id, 0)
                D[i][j]  = tf * idf

        # ── Step 3: Truncated SVD — core LSA step ───────────────────────
        k = min(self.components, num_docs - 1, num_terms - 1)
        self.svd    = TruncatedSVD(n_components=k, random_state=42)
        lsa_matrix  = self.svd.fit_transform(D.T)    # (num_docs x k)

        # ── Step 4: Normalize for cosine similarity ──────────────────────
        self.normalizer  = Normalizer(copy=True)
        self.doc_vectors = self.normalizer.fit_transform(lsa_matrix)

        # Store index info for rank()
        self.vectorizer = {
            "index":       index,
            "term_to_idx": term_to_idx,
            "num_terms":   num_terms,
            "num_docs":    num_docs,
        }

        print(f"[LSA/models] Built | Terms={num_terms} | Docs={num_docs} | k={k}")

    def rank(self, queries):
        """
        For each query:
        1. Build TF-IDF vector in original vocabulary
        2. Project into LSA topic space via SVD
        3. Cosine similarity with all doc vectors
        4. Return ranked doc IDs
        """

        index       = self.vectorizer["index"]
        term_to_idx = self.vectorizer["term_to_idx"]
        num_terms   = self.vectorizer["num_terms"]
        num_docs    = self.vectorizer["num_docs"]

        doc_IDs_ordered = []

        for query in queries:

            # Flatten query tokens
            q_tokens = []
            for sentence in query:
                q_tokens.extend(sentence)
            q_count = Counter(q_tokens)

            # Build TF-IDF query vector
            Q_vector = np.zeros(num_terms)
            for term, tf in q_count.items():
                if term in term_to_idx:
                    i            = term_to_idx[term]
                    df           = len(index[term])
                    idf          = np.log(num_docs / df)
                    Q_vector[i]  = tf * idf

            # Project query into LSA space
            Q_lsa = self.svd.transform(Q_vector.reshape(1, -1))  # (1, k)
            Q_lsa = self.normalizer.transform(Q_lsa)              # normalize

            # Cosine similarity (dot product of normalized vectors)
            scores      = np.dot(self.doc_vectors, Q_lsa.T).flatten()
            scored_docs = list(zip(self.docIDs, scores))
            scored_docs.sort(key=lambda x: x[1], reverse=True)

            doc_IDs_ordered.append([doc_id for doc_id, _ in scored_docs])

        return doc_IDs_ordered
