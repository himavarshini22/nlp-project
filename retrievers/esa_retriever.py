import numpy as np
import time
import pickle
import os
from collections import Counter
from retrievers.base_retriever import BaseRetriever

class ESARetriever(BaseRetriever):

	def __init__(self, config):
		self.weights_file   = config.get("weights_file", "models/esa_weights.pkl")
		self.docIDs         = None
		self.processed_docs = None
		self.concept_matrix = None
		self.terms          = None
		self.term_to_idx    = None

	def train(self, docs, docIDs):
		

		num_docs = len(docIDs)

		print("\n" + "=" * 55)
		print("esaretriever: training")
		print("=" * 55)

		train_start = time.time()

		index = {}

		for i in range(num_docs):

			curr_docID = docIDs[i]
			tokens     = []

			for sentence in docs[i]:
				tokens.extend(sentence)

			for t in tokens:
				if t not in index:
					index[t] = {curr_docID: 1}
				else:
					if curr_docID not in index[t]:
						index[t][curr_docID] = 1
					else:
						index[t][curr_docID] += 1

		self.terms       = list(index.keys())
		self.term_to_idx = {term: i for i, term in enumerate(self.terms)}

		num_terms = len(self.terms)

		print(f"vocabulary size : {num_terms} terms")
		print(f"number of concepts (docs) : {num_docs}")

		self.concept_matrix = np.zeros((num_terms, num_docs))

		for term, posting in index.items():

			i   = self.term_to_idx[term]
			df  = len(posting)
			idf = np.log(num_docs / df)

			for j in range(num_docs):
				d_id = docIDs[j]
				tf   = posting.get(d_id, 0)
				self.concept_matrix[i][j] = tf * idf

		for j in range(num_docs):
			col_norm = np.linalg.norm(self.concept_matrix[:, j])
			if col_norm > 0:
				self.concept_matrix[:, j] /= col_norm

		train_time = time.time() - train_start

		print(f"training time : {train_time:.2f} seconds")
		print(f"[Memory] concept_matrix : "
			  f"{self.concept_matrix.nbytes / (1024**2):.2f} MB "
			  f"({num_terms} terms x {num_docs} concepts)")

		weights = {
			"concept_matrix" : self.concept_matrix,
			"terms"          : self.terms,
			"term_to_idx"    : self.term_to_idx,
			"docIDs"         : docIDs,
		}
		os.makedirs(os.path.dirname(self.weights_file), exist_ok=True)
		pickle.dump(weights, open(self.weights_file, "wb"))
		print(f"weights saved to: {self.weights_file}")
		print("=" * 55 + "\n")

	def build_index(self, docs, docIDs):
		

		self.processed_docs = docs
		self.docIDs         = docIDs

		if os.path.exists(self.weights_file):
			print(f"\nloading weights from: {self.weights_file}")
			weights          = pickle.load(open(self.weights_file, "rb"))
			self.concept_matrix = weights["concept_matrix"]
			self.terms          = weights["terms"]
			self.term_to_idx    = weights["term_to_idx"]
			self.docIDs         = weights["docIDs"]
			print(f"weights loaded successfully.")
		else:
			self.train(docs, docIDs)

	def rank(self, queries):
		

		num_docs    = len(self.docIDs)
		num_queries = len(queries)
		num_terms   = len(self.terms)
		num_concepts = self.concept_matrix.shape[1]

		print("=" * 55)
		print("esaretriever: ranking")
		print("=" * 55)

		doc_concept_matrix = np.dot(self.concept_matrix.T, self.concept_matrix)

		rank_start      = time.time()
		doc_IDs_ordered = []

		for query in queries:

			q_tokens = []
			for sent in query:
				q_tokens.extend(sent)

			q_count = Counter(q_tokens)

			q_term_vector = np.zeros(num_terms)

			for term, tf in q_count.items():
				if term in self.term_to_idx:
					i  = self.term_to_idx[term]
					df = np.count_nonzero(self.concept_matrix[i])
					if df > 0:
						idf = np.log(num_concepts / df)
						q_term_vector[i] = tf * idf

			q_concept = np.dot(self.concept_matrix.T, q_term_vector)
			q_norm    = np.linalg.norm(q_concept)

			scores = []

			for j in range(num_docs):

				d_concept = doc_concept_matrix[j]
				d_norm    = np.linalg.norm(d_concept)
				denom     = q_norm * d_norm

				if denom == 0:
					cos_sim = 0
				else:
					cos_sim = np.dot(q_concept, d_concept) / denom

				scores.append((self.docIDs[j], cos_sim))

			scores.sort(key=lambda x: x[1], reverse=True)
			ordered_docs = [doc_id for doc_id, _ in scores]
			doc_IDs_ordered.append(ordered_docs)

		rank_time = time.time() - rank_start

		print(f"\n[Ranking] Total inference time for {num_queries} queries : "
			  f"{rank_time:.2f} seconds")
		print(f"[Ranking] Average time per query : "
			  f"{rank_time / num_queries * 1000:.2f} ms")
		print("=" * 55 + "\n")

		return doc_IDs_ordered