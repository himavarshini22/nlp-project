import os
from retrievers.base_retriever import BaseRetriever

class KMeansRetriever(BaseRetriever):
    def __init__(self, config):
        self.n_clusters = config.get("n_clusters", 10)
        self.weights_file = config.get("weights_file", "models/kmeans_weights.pkl")
        self.docIDs = None

    def train(self, docs, docIDs):
        pass

    def build_index(self, docs, docIDs):
        if os.path.exists(self.weights_file):
            pass
        else:
            self.train(docs, docIDs)
        self.docIDs = docIDs

    def rank(self, queries):
        pass
