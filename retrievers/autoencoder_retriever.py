import os
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from retrievers.base_retriever import BaseRetriever

class Autoencoder(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super(Autoencoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, hidden_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, input_dim),
            nn.ReLU()
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return encoded, decoded

class AutoencoderRetriever(BaseRetriever):
    def __init__(self, config):
        self.hidden_dim = config.get("hidden_dim", 64)
        self.weights_file = config.get("weights_file", "models/autoencoder_weights.pt")
        self.epochs = config.get("epochs", 10)
        self.lr = config.get("lr", 0.0001)
        self.nonzero_weight = config.get("nonzero_weight", 10.0)
        self.docIDs = None
        self.vectorizer = TfidfVectorizer(max_features=5000)
        self.model = None
        self.doc_embeddings = None

    def flatten_docs(self, docs):
        return [" ".join([" ".join(sent) for sent in doc]) for doc in docs]

    def train(self, docs):
        print("model not found. training new autoencoder model.")
        flat_docs = self.flatten_docs(docs)
        X = self.vectorizer.fit_transform(flat_docs).toarray()
        X_tensor = torch.tensor(X, dtype=torch.float32)

        self.model = Autoencoder(X.shape[1], self.hidden_dim)
        optimizer = optim.Adam(self.model.parameters(), lr=self.lr)
        
        for epoch in range(self.epochs):
            optimizer.zero_grad()
            encoded, decoded = self.model(X_tensor)
            
            mask = (X_tensor > 0).float()
            weights = mask * self.nonzero_weight + (1.0 - mask)
            loss = (weights * (decoded - X_tensor) ** 2).mean()
            
            print(f"epoch {epoch+1}/{self.epochs}, loss: {loss.item():.4f}")
            loss.backward()
            optimizer.step()

        os.makedirs(os.path.dirname(self.weights_file), exist_ok=True)
        torch.save({'model_state_dict': self.model.state_dict(), 'vocab': self.vectorizer.vocabulary_}, self.weights_file)

    def build_index(self, docs, docIDs):
        if os.path.exists(self.weights_file):
            flat_docs = self.flatten_docs(docs)
            checkpoint = torch.load(self.weights_file, weights_only=False)
            self.model = Autoencoder(len(checkpoint['vocab']), self.hidden_dim)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.vectorizer.fit(flat_docs)
            self.vectorizer.vocabulary_ = checkpoint['vocab']
            X_tensor = torch.tensor(self.vectorizer.transform(flat_docs).toarray(), dtype=torch.float32)
        else:
            self.train(docs)
            flat_docs = self.flatten_docs(docs)
            X_tensor = torch.tensor(self.vectorizer.transform(flat_docs).toarray(), dtype=torch.float32)
            
        with torch.no_grad():
            self.doc_embeddings, _ = self.model(X_tensor)
        self.docIDs = docIDs

    def rank(self, queries):
        flat_queries = self.flatten_docs(queries)
        Q_tensor = torch.tensor(self.vectorizer.transform(flat_queries).toarray(), dtype=torch.float32)
        with torch.no_grad():
            query_embeddings, _ = self.model(Q_tensor)
            
        sim_matrix = cosine_similarity(query_embeddings.numpy(), self.doc_embeddings.numpy())
        
        result = []
        for i in range(len(queries)):
            doc_scores = [{"docID": self.docIDs[j], "score": float(sim_matrix[i][j])} for j in range(len(self.docIDs))]
            doc_scores = sorted(doc_scores, key=lambda x: x["score"], reverse=True)
            result.append([doc["docID"] for doc in doc_scores])
        return result

