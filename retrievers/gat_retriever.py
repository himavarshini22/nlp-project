import os
from retrievers.base_retriever import BaseRetriever

class GATRetriever(BaseRetriever):
    def __init__(self, config):
        self.epochs = config.get("epochs", 50)
        self.weights_file = config.get("weights_file", "models/gat_weights.pt")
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
