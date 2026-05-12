class BaseRetriever:
    def build_index(self, docs, docIDs):
        raise NotImplementedError

    def train(self, docs, docIDs):
        raise NotImplementedError

    def rank(self, queries):
        raise NotImplementedError
