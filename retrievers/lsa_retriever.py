import os
import pickle
import numpy as np
from collections import Counter
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import Normalizer

from retrievers.base_retriever import BaseRetriever

class LSARetriever(BaseRetriever):

    def __init__(self, config):
        self.components = config.get("components", 100)

        self.weights_file = config.get("weights_file", "models/lsa_weights.pkl")

        self.vectorizer = None   # term-to-index mapping + index
        self.svd        = None   # fitted TruncatedSVD object
        self.normalizer = None   # fitted Normalizer
        self.doc_vectors = None  # LSA document matrix (num_docs x k)
        self.docIDs     = None   # list of document IDs

    def train(self, docs, docIDs):
        

        self.docIDs = docIDs
        num_docs = len(docIDs)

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

        D_T = D.T

        k = min(self.components, num_docs - 1, num_terms - 1)

        self.svd = TruncatedSVD(n_components=k, random_state=42)
        lsa_matrix = self.svd.fit_transform(D_T)      # shape: (num_docs, k)

        self.normalizer = Normalizer(copy=True)
        self.doc_vectors = self.normalizer.fit_transform(lsa_matrix)

        self.vectorizer = {
            "index":        index,
            "term_to_idx":  term_to_idx,
            "num_terms":    num_terms,
            "num_docs":     num_docs,
        }

        os.makedirs(os.path.dirname(self.weights_file), exist_ok=True)
        with open(self.weights_file, "wb") as f:
            pickle.dump({
                "vectorizer":  self.vectorizer,
                "svd":         self.svd,
                "normalizer":  self.normalizer,
                "doc_vectors": self.doc_vectors,
                "docIDs":      self.docIDs,
            }, f)

        print(f"trained | terms: {num_terms} | docs: {num_docs} | topics k={k}")
        print(f"weights saved to {self.weights_file}")

    def build_index(self, docs, docIDs):
        

        if os.path.exists(self.weights_file):
            print(f"loading saved weights from {self.weights_file}")
            with open(self.weights_file, "rb") as f:
                saved = pickle.load(f)

            self.vectorizer  = saved["vectorizer"]
            self.svd         = saved["svd"]
            self.normalizer  = saved["normalizer"]
            self.doc_vectors = saved["doc_vectors"]
            self.docIDs      = saved["docIDs"]

            print(f"weights loaded successfully")
        else:
            print(f"no saved weights found. training from scratch")
            self.train(docs, docIDs)

    def rank(self, queries):
        

        index       = self.vectorizer["index"]
        term_to_idx = self.vectorizer["term_to_idx"]
        num_terms   = self.vectorizer["num_terms"]
        num_docs    = self.vectorizer["num_docs"]
        docIDs      = self.docIDs

        doc_IDs_ordered = []

        for query in queries:

            q_tokens = []
            for sentence in query:
                q_tokens.extend(sentence)

            q_count = Counter(q_tokens)

            Q_vector = np.zeros(num_terms)

            for term, tf in q_count.items():
                if term in term_to_idx:              # skip OOV terms
                    i   = term_to_idx[term]
                    df  = len(index[term])
                    idf = np.log(num_docs / df)
                    Q_vector[i] = tf * idf

            Q_lsa = self.svd.transform(Q_vector.reshape(1, -1))   # (1, k)
            Q_lsa = self.normalizer.transform(Q_lsa)               # normalize

            scores = np.dot(self.doc_vectors, Q_lsa.T).flatten()   # (num_docs,)

            scored_docs = list(zip(docIDs, scores))
            scored_docs.sort(key=lambda x: x[1], reverse=True)

            ordered_docs = [doc_id for doc_id, _ in scored_docs]
            doc_IDs_ordered.append(ordered_docs)

        return doc_IDs_ordered
