from models.base_retriever import BaseRetriever

class LSARetriever(BaseRetriever):
    def __init__(self, components=100):
        self.components = components
        self.vectorizer = None
        self.svd = None
        self.doc_vectors = None
        self.docIDs = None

    def build_index(self, docs, docIDs):
        pass

    def rank(self, queries):
        pass
