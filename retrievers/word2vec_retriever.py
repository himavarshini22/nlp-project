import os
import pickle
import numpy as np
from collections import Counter

from retrievers.base_retriever import BaseRetriever

class Word2VecRetriever(BaseRetriever):
    

    def __init__(self, config):
        self.config = config
        self.dataset_name = config.get("dataset", "brown")
        
        self.vector_size = config.get("vector_size", 300)
        self.window = config.get("window", 10)
        self.min_count = config.get("min_count", 2)
        self.epochs = config.get("epochs", 10)
        
        self.weights_file = f"models/word2vec_{self.dataset_name}_v{self.vector_size}_w{self.window}_mc{self.min_count}_e{self.epochs}.pkl"
        
        self.word_vectors = None
        self.doc_vectors = None
        self.docIDs = None
        self.vector_dim = None
        self.idf_weights = {}

    def train_external_model(self):
        
        import nltk
        from gensim.models import Word2Vec
        
        print(f"weights not found at {self.weights_file}.")
        print(f"automatically training word2vec on the '{self.dataset_name}' corpus")
        
        nltk.download(self.dataset_name, quiet=True)
        nltk.download('punkt', quiet=True)
        nltk.download('punkt_tab', quiet=True)
        
        if self.dataset_name == "brown":
            from nltk.corpus import brown as corpus
        elif self.dataset_name == "gutenberg":
            from nltk.corpus import gutenberg as corpus
        else:
            raise ValueError(f"[Word2Vec] Unsupported dataset for auto-training: {self.dataset_name}. Supported: 'brown', 'gutenberg'.")
            
        dataset = corpus.sents()
        
        print(f"training model (this may take a moment)")
        print(f"hyperparameters: vector_size={self.vector_size}, window={self.window}, min_count={self.min_count}, epochs={self.epochs}")
        model = Word2Vec(
            sentences=dataset, 
            vector_size=self.vector_size, 
            window=self.window, 
            min_count=self.min_count, 
            workers=4,
            epochs=self.epochs
        )
        
        word_vectors = {}
        for word in model.wv.index_to_key:
            word_vectors[word] = model.wv[word]
            
        os.makedirs(os.path.dirname(self.weights_file), exist_ok=True)
        with open(self.weights_file, "wb") as f:
            pickle.dump(word_vectors, f)
            
        print(f"successfully saved {len(word_vectors)} word vectors to {self.weights_file}.")

    def get_text_vector(self, text_tokens):
        
        vectors = []
        weights = []
        
        q_count = Counter(text_tokens)
        
        for token, tf in q_count.items():
            if token in self.word_vectors:
                vectors.append(self.word_vectors[token])
                idf = self.idf_weights.get(token, 1.0)
                weights.append(tf * idf)
        
        if len(vectors) == 0:
            return np.zeros(self.vector_dim)
            
        return np.average(vectors, weights=weights, axis=0)

    def train(self, docs, docIDs):
        
        print("this retriever uses externally pre-trained weights. ignoring pipeline train().")
        pass

    def build_index(self, docs, docIDs):
        
        if not os.path.exists(self.weights_file):
            self.train_external_model()
            
        print(f"loading weights from {self.weights_file}")
        with open(self.weights_file, "rb") as f:
            self.word_vectors = pickle.load(f)
            
        self.vector_dim = len(next(iter(self.word_vectors.values())))
        
        print("computing idf weights for target corpus")
        num_docs = len(docs)
        for doc in docs:
            unique_tokens = set()
            for sentence in doc:
                unique_tokens.update(sentence)
            for token in unique_tokens:
                self.idf_weights[token] = self.idf_weights.get(token, 0) + 1
                
        for token in self.idf_weights:
            self.idf_weights[token] = np.log(num_docs / self.idf_weights[token])
            
        self.docIDs = docIDs
        print(f"computing tf-idf weighted document vectors")
        
        doc_vectors = []
        for doc in docs:
            tokens = []
            for sentence in doc:
                tokens.extend(sentence)
                
            doc_vec = self.get_text_vector(tokens)
            
            norm = np.linalg.norm(doc_vec)
            if norm > 0:
                doc_vec = doc_vec / norm
                
            doc_vectors.append(doc_vec)
            
        self.doc_vectors = np.array(doc_vectors)
        print(f"document vectors computed for {len(docs)} documents.")

    def rank(self, queries):
        
        doc_IDs_ordered = []
        for query in queries:
            tokens = []
            for sentence in query:
                tokens.extend(sentence)
                
            q_vec = self.get_text_vector(tokens)
            norm = np.linalg.norm(q_vec)
            if norm > 0:
                q_vec = q_vec / norm
                
            scores = np.dot(self.doc_vectors, q_vec)
            
            scored_docs = list(zip(self.docIDs, scores))
            scored_docs.sort(key=lambda x: x[1], reverse=True)
            
            ordered_docs = [doc_id for doc_id, _ in scored_docs]
            doc_IDs_ordered.append(ordered_docs)
            
        return doc_IDs_ordered
