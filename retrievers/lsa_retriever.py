import os
import pickle
import numpy as np
from collections import Counter
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import Normalizer

from retrievers.base_retriever import BaseRetriever


class LSARetriever(BaseRetriever):

    def __init__(self, config):
        # Number of latent topics (k) — tunable via config.yaml
        self.components = config.get("components", 100)

        # Where to save/load the trained model weights
        self.weights_file = config.get("weights_file", "models/lsa_weights.pkl")

        # These will be filled during train()
        self.vectorizer = None   # term-to-index mapping + index
        self.svd        = None   # fitted TruncatedSVD object
        self.normalizer = None   # fitted Normalizer
        self.doc_vectors = None  # LSA document matrix (num_docs x k)
        self.docIDs     = None   # list of document IDs

    # ------------------------------------------------------------------
    # train(): Build TF-IDF matrix, apply SVD, save weights to disk
    # ------------------------------------------------------------------
    def train(self, docs, docIDs):
        """
        Trains the LSA model:
        1. Builds an inverted index and TF-IDF matrix from documents
        2. Applies Truncated SVD to project into latent topic space
        3. Normalizes document vectors for cosine similarity
        4. Saves everything to self.weights_file

        Parameters
        ----------
        docs    : list of list of list of str
                  Each doc is a list of sentences; each sentence is a list of tokens
        docIDs  : list of int
                  Document IDs corresponding to each doc
        """

        self.docIDs = docIDs
        num_docs = len(docIDs)

        # ── Step 1: Build inverted index (token → {docID: count}) ──────
        index = {}
        for i, doc in enumerate(docs):
            curr_docID = docIDs[i]
            tokens = []
            for sentence in doc:
                tokens.extend(sentence)          # flatten sentences → tokens

            for t in tokens:
                if t not in index:
                    index[t] = {curr_docID: 1}
                else:
                    if curr_docID not in index[t]:
                        index[t][curr_docID] = 1
                    else:
                        index[t][curr_docID] += 1

        # ── Step 2: Build TF-IDF term-document matrix ──────────────────
        # Shape: (num_terms x num_docs)
        terms = list(index.keys())
        num_terms = len(terms)
        term_to_idx = {term: i for i, term in enumerate(terms)}

        D = np.zeros((num_terms, num_docs))

        for term, posting in index.items():
            i = term_to_idx[term]
            df  = len(posting)                        # document frequency
            idf = np.log(num_docs / df)               # inverse doc frequency

            for j, d_id in enumerate(docIDs):
                tf = posting.get(d_id, 0)             # term frequency in doc
                D[i][j] = tf * idf                    # TF-IDF weight

        # ── Step 3: Truncated SVD — the core LSA step ──────────────────
        # Transpose: TruncatedSVD expects shape (samples x features)
        # i.e., (num_docs x num_terms)
        D_T = D.T

        # k cannot exceed matrix dimensions
        k = min(self.components, num_docs - 1, num_terms - 1)

        self.svd = TruncatedSVD(n_components=k, random_state=42)
        lsa_matrix = self.svd.fit_transform(D_T)      # shape: (num_docs, k)

        # ── Step 4: Normalize for cosine similarity ─────────────────────
        self.normalizer = Normalizer(copy=True)
        self.doc_vectors = self.normalizer.fit_transform(lsa_matrix)

        # Save term index and inverted index for use in rank()
        self.vectorizer = {
            "index":        index,
            "term_to_idx":  term_to_idx,
            "num_terms":    num_terms,
            "num_docs":     num_docs,
        }

        # ── Step 5: Save weights to disk ────────────────────────────────
        os.makedirs(os.path.dirname(self.weights_file), exist_ok=True)
        with open(self.weights_file, "wb") as f:
            pickle.dump({
                "vectorizer":  self.vectorizer,
                "svd":         self.svd,
                "normalizer":  self.normalizer,
                "doc_vectors": self.doc_vectors,
                "docIDs":      self.docIDs,
            }, f)

        print(f"[LSA] Trained | Terms: {num_terms} | Docs: {num_docs} | Topics k={k}")
        print(f"[LSA] Weights saved to {self.weights_file}")

    # ------------------------------------------------------------------
    # build_index(): Load weights if they exist, else train from scratch
    # ------------------------------------------------------------------
    def build_index(self, docs, docIDs):
        """
        If a saved weights file exists, load it (fast).
        Otherwise, train from scratch and save weights.

        Parameters
        ----------
        docs    : list of list of list of str
        docIDs  : list of int
        """

        if os.path.exists(self.weights_file):
            print(f"[LSA] Loading saved weights from {self.weights_file}")
            with open(self.weights_file, "rb") as f:
                saved = pickle.load(f)

            self.vectorizer  = saved["vectorizer"]
            self.svd         = saved["svd"]
            self.normalizer  = saved["normalizer"]
            self.doc_vectors = saved["doc_vectors"]
            self.docIDs      = saved["docIDs"]

            print(f"[LSA] Weights loaded successfully")
        else:
            print(f"[LSA] No saved weights found. Training from scratch...")
            self.train(docs, docIDs)

    # ------------------------------------------------------------------
    # rank(): Project each query into LSA space and rank documents
    # ------------------------------------------------------------------
    def rank(self, queries):
        """
        Ranks documents by cosine similarity in LSA topic space.

        Steps for each query:
        1. Build TF-IDF vector in original vocabulary space
        2. Project into LSA topic space using fitted SVD
        3. Normalize the query vector
        4. Compute cosine similarity with all document vectors
        5. Return documents sorted by similarity (descending)

        Parameters
        ----------
        queries : list of list of list of str
                  Each query is a list of sentences; each sentence is a list of tokens

        Returns
        -------
        list of list of int
            ith sub-list = document IDs ranked by relevance to ith query
        """

        index       = self.vectorizer["index"]
        term_to_idx = self.vectorizer["term_to_idx"]
        num_terms   = self.vectorizer["num_terms"]
        num_docs    = self.vectorizer["num_docs"]
        docIDs      = self.docIDs

        doc_IDs_ordered = []

        for query in queries:

            # ── Step 1: Flatten query tokens ────────────────────────────
            q_tokens = []
            for sentence in query:
                q_tokens.extend(sentence)

            q_count = Counter(q_tokens)

            # ── Step 2: Build TF-IDF query vector ───────────────────────
            Q_vector = np.zeros(num_terms)

            for term, tf in q_count.items():
                if term in term_to_idx:              # skip OOV terms
                    i   = term_to_idx[term]
                    df  = len(index[term])
                    idf = np.log(num_docs / df)
                    Q_vector[i] = tf * idf

            # ── Step 3: Project query into LSA topic space ───────────────
            # svd.transform expects shape (1, num_terms)
            Q_lsa = self.svd.transform(Q_vector.reshape(1, -1))   # (1, k)
            Q_lsa = self.normalizer.transform(Q_lsa)               # normalize

            # ── Step 4: Cosine similarity = dot product (both normalized)
            scores = np.dot(self.doc_vectors, Q_lsa.T).flatten()   # (num_docs,)

            # ── Step 5: Sort by score descending ────────────────────────
            scored_docs = list(zip(docIDs, scores))
            scored_docs.sort(key=lambda x: x[1], reverse=True)

            ordered_docs = [doc_id for doc_id, _ in scored_docs]
            doc_IDs_ordered.append(ordered_docs)

        return doc_IDs_ordered
