import torch
from sentence_transformers import SentenceTransformer, util
from retrievers.base_retriever import BaseRetriever

class SentenceTransformerRetriever(BaseRetriever):
    

    def __init__(self, config):
        self.config = config
        self.model_name = config.get("model_name", "all-MiniLM-L6-v2")
        print(f"initializing model: {self.model_name}")
        self.model = SentenceTransformer(self.model_name)
        self.doc_vectors = None
        self.docIDs = None

    def flatten_text(self, text_structure):
        
        sentences = []
        for sentence in text_structure:
            sentences.append(" ".join(sentence))
        return " ".join(sentences)

    def train(self, docs, docIDs):
        
        print("this retriever uses externally pre-trained weights. ignoring pipeline train().")
        pass

    def build_index(self, docs, docIDs):
        
        self.docIDs = docIDs
        print(f"encoding {len(docs)} documents")
        
        doc_strings = [self.flatten_text(doc) for doc in docs]
        
        self.doc_vectors = self.model.encode(doc_strings, convert_to_tensor=True, show_progress_bar=True)
        print(f"successfully encoded documents.")

    def rank(self, queries):
        
        doc_IDs_ordered = []
        
        query_strings = []
        for query in queries:
            q_str = self.flatten_text(query)
            if "bge" in self.model_name.lower():
                q_str = "Represent this sentence for searching relevant passages: " + q_str
            query_strings.append(q_str)
        
        query_vectors = self.model.encode(query_strings, convert_to_tensor=True)
        
        cosine_scores = util.cos_sim(query_vectors, self.doc_vectors)
        
        for i in range(len(queries)):
            scores = cosine_scores[i].cpu().numpy()
            
            scored_docs = list(zip(self.docIDs, scores))
            scored_docs.sort(key=lambda x: x[1], reverse=True)
            
            ordered_docs = [doc_id for doc_id, _ in scored_docs]
            doc_IDs_ordered.append(ordered_docs)
            
        return doc_IDs_ordered
