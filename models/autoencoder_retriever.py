from models.base_retriever import BaseRetriever

class AutoencoderRetriever(BaseRetriever):
    def __init__(self):
        self.docIDs = None

    def build_index(self, docs, docIDs):
        pass

    def rank(self, queries):
        pass
