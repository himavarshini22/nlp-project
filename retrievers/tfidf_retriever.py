# from util import *

# Add your import statements here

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
		"""
		Builds the document index in terms of the document
		IDs and stores it in the 'index' class variable

		Parameters
		----------
		arg1 : list
			A list of lists of lists where each sub-list is
			a document and each sub-sub-list is a sentence of the document
		arg2 : list
			A list of integers denoting IDs of the documents
		Returns
		-------
		None
		"""

		index = None
		#Initialize index as a dictionary
		index ={}
		for i in range(0,len(docIDs)):
			#Retrieve the current document and its id
			curr_docID = docIDs[i]
			curr_doc = docs[i]
			tokens =[]

			#Flatten the sentence sub-sub list into tokens vector
			for sentence in curr_doc:
				tokens.extend(sentence)
			
			for t in tokens:
				#Add the current token as a key into index dictionary if it is not already present
				if t not in index:
					index[t] = {curr_docID:1}
				else:
				# Add the curr_docID as key into current_token dictionary inside index dictionary if curr_docID not present
					if curr_docID not in index[t]:
						index[t][curr_docID] = 1
				# Increase the value of curr_docID by 1 if already present
					else:
						index[t][curr_docID]+=1			
			


		self.index = (index,docIDs)
		return index
	
	def rank(self, queries):
		"""
		Rank the documents according to relevance for each query

		Parameters
		----------
		arg1 : list
			A list of lists of lists where each sub-list is a query and
			each sub-sub-list is a sentence of the query
		

		Returns
		-------
		list
			A list of lists of integers where the ith sub-list is a list of IDs
			of documents in their predicted order of relevance to the ith query
		"""

		index, docIDs = self.index

		num_docs = len(docIDs)
		terms = list(index.keys())
		num_terms = len(terms)

		# term -> row index mapping
		term_to_idx = {term:i for i,term in enumerate(terms)}

		# Build TF-IDF document matrix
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

	# def rank(self, queries):
	# 	"""
	# 	Rank the documents according to relevance for each query

	# 	Parameters
	# 	----------
	# 	arg1 : list
	# 		A list of lists of lists where each sub-list is a query and
	# 		each sub-sub-list is a sentence of the query
		

	# 	Returns
	# 	-------
	# 	list
	# 		A list of lists of integers where the ith sub-list is a list of IDs
	# 		of documents in their predicted order of relevance to the ith query
	# 	"""

	# 	index, docIDs = self.index
	# 	num_docs = len(docIDs)
	# 	num_terms = len(index.keys())
	# 	terms = list(index.keys())

	# 	#constructing term document matrix
	# 	D = np.zeros((num_terms,num_docs))

	# 	for i in range(num_terms):
	# 		for j in range(num_docs):
	# 			t = terms[i]
	# 			d_id = docIDs[j]
	# 			#Retrive the value of curr doc ID from the current term dictionary inside index dictionary
	# 			tf = index[t][d_id] if d_id in index[t] else 0

	# 			#calculate total number of documents containing the current term
	# 			df = len(index[t])
	# 			idf = np.log(num_docs/df)

	# 			#calculate tf-idf
	# 			tf_idf = tf*idf
	# 			D[i][j] = tf_idf

		
	# 	doc_IDs_ordered = []

	# 	for query in queries:
	# 		q_tokens = []
	# 		#Flatten the sentence sub-sub list into query tokens vector
	# 		for sent in query:
	# 			q_tokens.extend(sent)
			
	# 		Q_vector = []
	# 		for i in range(num_terms):
	# 			t = terms[i]
	# 			#calculate the frequency of term t in query vector
	# 			tf = q_tokens.count(t)

	# 			#calculate the no of docs in which term t is present
	# 			df = len(index[t])

	# 			#calculate tf-idf
	# 			idf = np.log(num_docs/df)
	# 			Q_vector.append(tf*idf)

	# 		scores = []
	# 		for j in range(num_docs):
	# 			d_vec = D[:,j]
	# 			#Calculate cosine similariy between query vector and each document vector

	# 			n = np.dot(d_vec,Q_vector)
	# 			d = np.linalg.norm(Q_vector) * np.linalg.norm(d_vec)
	# 			cos_sim =0
	# 			if d!=0:
	# 				cos_sim = n/d
				
	# 			scores.append((docIDs[j],cos_sim))
	# 		#Sort the scores vector with respect to cosine similarity score in decreasing order
	# 		scores.sort(key =lambda x:x[1], reverse=True)

	# 		ordered_docs = []

	# 		for d_ids,sim in scores:
	# 			ordered_docs.append(d_ids)
			
	# 		#append the ordered docs of each query into the answer list
	# 		doc_IDs_ordered.append(ordered_docs)
	
	# 	return doc_IDs_ordered




