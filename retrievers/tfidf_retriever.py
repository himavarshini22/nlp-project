

import numpy as np
from collections import Counter
import time
import pandas as pd
from retrievers.base_retriever import BaseRetriever

class TFIDFRetriever(BaseRetriever):

	def __init__(self):
		self.index = None
		self.time =[]

	def train(self, docs, docIDs):
		pass

	def build_index(self, docs, docIDs):
		

		index = None
		index ={}
		for i in range(0,len(docIDs)):
			curr_docID = docIDs[i]
			curr_doc = docs[i]
			tokens =[]

			for sentence in curr_doc:
				tokens.extend(sentence)
			
			for t in tokens:
				if t not in index:
					index[t] = {curr_docID:1}
				else:
					if curr_docID not in index[t]:
						index[t][curr_docID] = 1
					else:
						index[t][curr_docID]+=1			
			

		self.index = (index,docIDs)
		return index
	
	def rank(self, queries):
		

		index, docIDs = self.index

		num_docs = len(docIDs)
		terms = list(index.keys())
		num_terms = len(terms)

		term_to_idx = {term:i for i,term in enumerate(terms)}

		D = np.zeros((num_terms, num_docs))

		idf = {}

		for term, posting in index.items():

			i = term_to_idx[term]
			df = len(posting)
			idf[term] = np.log(num_docs / df)

			for j, d_id in enumerate(docIDs):

				tf = posting.get(d_id, 0)
				D[i][j] = tf * idf[term]

		doc_IDs_ordered = []

		for query in queries:
			start_time = time.time()
			q_tokens = []
			for sent in query:
				q_tokens.extend(sent)

			q_count = Counter(q_tokens)

			Q_vector = np.zeros(num_terms)

			for term, tf in q_count.items():

				if term in term_to_idx:

					i = term_to_idx[term]

					idf_val = idf[term]

					Q_vector[i] = tf * idf_val

			scores = []

			q_norm = np.linalg.norm(Q_vector)

			for j in range(num_docs):

				d_vec = D[:, j]

				denom = q_norm * np.linalg.norm(d_vec)
				
				cos_sim = 0
				if denom != 0:
					cos_sim = np.dot(d_vec, Q_vector) / denom

				scores.append((docIDs[j], cos_sim))

			scores.sort(key=lambda x: x[1], reverse=True)

			ordered_docs = [doc_id for doc_id, _ in scores]

			doc_IDs_ordered.append(ordered_docs)
			end_time = time.time()
			self.time.append(end_time - start_time)

		times_df = pd.DataFrame({
        "Query_ID": list(range(1, len(self.time)+1)),
        "Retrieval_Time_Seconds": self.time
        })

		times_df.to_csv(
			"results/vsm_query_times.csv",
			index = False
		)

		return doc_IDs_ordered

		

			

				

			
	

