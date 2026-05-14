import os
import pickle
import numpy as np
import pandas as pd
import time
from collections import Counter
from sklearn.cluster import KMeans

from retrievers.base_retriever import BaseRetriever

class KMeansRetriever(BaseRetriever):

    def __init__(self, config):

        self.n_clusters = config.get("n_clusters", 18)

        self.weights_file = config.get(
            "weights_file",
            "models/kmeans_weights.pkl"
        )

        self.docIDs = None

        self.index = None
        self.D = None
        self.term_to_idx = None
        self.idf = None

        self.kmeans = None
        self.doc_clusters = None
        self.times = []

    def train(self, docs, docIDs):

        # Building an inverted index
        index = {}

        for i in range(len(docIDs)):

            curr_docID = docIDs[i]
            curr_doc = docs[i]

            tokens = []

            for sentence in curr_doc:
                tokens.extend(sentence)

            for t in tokens:

                if t not in index:
                    index[t] = {curr_docID: 1}

                else:

                    if curr_docID not in index[t]:
                        index[t][curr_docID] = 1

                    else:
                        index[t][curr_docID] += 1

        self.index = (index, docIDs)

        num_docs = len(docIDs)

        terms = list(index.keys())
        num_terms = len(terms)

        # Mapping each term to a  row index
        self.term_to_idx = {
            term: i for i, term in enumerate(terms)
        }

        self.idf = {}
        # Initialize term-document matrix
        self.D = np.zeros((num_terms, num_docs))

        # Calculating TF-IDF
        for term, posting in index.items():

            i = self.term_to_idx[term]

            df = len(posting)

            self.idf[term] = np.log(num_docs / df)

            for j, d_id in enumerate(docIDs):

                tf = posting.get(d_id, 0)

                self.D[i][j] = tf * self.idf[term]
        
        # Clustering document using KMeans 
        self.kmeans = KMeans(
            n_clusters=self.n_clusters,
            random_state=42,
            n_init=10
        )

        self.doc_clusters = self.kmeans.fit_predict(
            self.D.T
        )
        
        # Saving index, matrix and model
        os.makedirs(
                os.path.dirname(self.weights_file),
                exist_ok=True
            )
        with open(self.weights_file, "wb") as f:

            pickle.dump({
                "index": self.index,
                "D": self.D,
                "idf": self.idf,
                "term_to_idx": self.term_to_idx,
                "kmeans": self.kmeans,
                "doc_clusters": self.doc_clusters,
                "docIDs": docIDs
            }, f)

    def build_index(self, docs, docIDs):

        if os.path.exists(self.weights_file):

            with open(self.weights_file, "rb") as f:

                data = pickle.load(f)

                self.index = data["index"]
                self.D = data["D"]
                self.idf = data["idf"]
                self.term_to_idx = data["term_to_idx"]
                self.kmeans = data["kmeans"]
                self.doc_clusters = data["doc_clusters"]
                self.docIDs = data["docIDs"]

        else:

            self.train(docs, docIDs)

    def rank(self, queries):

        index, docIDs = self.index

        num_docs = len(docIDs)
        num_terms = len(self.term_to_idx)

        doc_IDs_ordered = []

        for query in queries:

            start_time = time.time()
            q_tokens = []

            for sent in query:
                q_tokens.extend(sent)

            q_count = Counter(q_tokens)

            Q_vector = np.zeros(num_terms)

            # Building TF-IDF vector for the query using the same vocabulary and idf
            for term, tf in q_count.items():

                if term in self.term_to_idx:

                    i = self.term_to_idx[term]

                    Q_vector[i] = tf * self.idf[term]

            # Predicting to which document cluster the query belongs to
            cluster_id = self.kmeans.predict(
                [Q_vector]
            )[0]

            cluster_doc_indices = np.where(
                self.doc_clusters == cluster_id
            )[0]

            scores = []

            q_norm = np.linalg.norm(Q_vector)

            # cosine similarity between the query and each document in the predicted cluster
            for j in cluster_doc_indices:

                d_vec = self.D[:, j]

                denom = q_norm * np.linalg.norm(d_vec)

                cos_sim = 0

                if denom != 0:
                    cos_sim = np.dot(
                        d_vec,
                        Q_vector
                    ) / denom

                scores.append(
                    (docIDs[j], cos_sim)
                )

            scores.sort(
                key=lambda x: x[1],
                reverse=True
            )

            ordered_docs = [
                doc_id for doc_id, _ in scores
            ]

            doc_IDs_ordered.append(
                ordered_docs
            )
            end_time = time.time()
            self.times.append(end_time-start_time)

        # Saving retrieval times for analysis
        times_df = pd.DataFrame({
        "Query_ID": list(range(1, len(self.times)+1)),
        "Retrieval_Time_Seconds": self.times
        })

        times_df.to_csv(
            "results/kmeans_query_times.csv",
            index=False
        )
        return doc_IDs_ordered