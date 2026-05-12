from util import *

# Add your import statements here
import math


class Evaluation():

	def queryPrecision(self, query_doc_IDs_ordered, query_id, true_doc_IDs, k):
		"""
		Computation of precision of the Information Retrieval System
		at a given value of k for a single query

		Parameters
		----------
		arg1 : list
			A list of integers denoting the IDs of documents in
			their predicted order of relevance to a query
		arg2 : int
			The ID of the query in question
		arg3 : list
			The list of IDs of documents relevant to the query (ground truth)
		arg4 : int
			The k value

		Returns
		-------
		float
			The precision value as a number between 0 and 1
		"""

		# Compute the total number of documents retrieved
		num_docs = len(query_doc_IDs_ordered)

		# Check if the value of k is valid
		if k > num_docs:
			print("Insufficient documents retrieved for given k")
			return -1

		# Initialize a variable to count the number of relevant documents
		num_relevant_docs = 0

		# Iterate over the top k ranked documents
		for doc_id in query_doc_IDs_ordered[:k]:
			# Check if the document ID is among the relevant documents
			if int(doc_id) in true_doc_IDs:
				num_relevant_docs += 1

		# Compute and return the precision value
		precision = num_relevant_docs / k

		return precision


	def meanPrecision(self, doc_IDs_ordered, query_ids, qrels, k):
		"""
		Computation of precision of the Information Retrieval System
		at a given value of k, averaged over all the queries

		Parameters
		----------
		arg1 : list
			A list of lists of integers where the ith sub-list is a list of IDs
			of documents in their predicted order of relevance to the ith query
		arg2 : list
			A list of IDs of the queries for which the documents are ordered
		arg3 : list
			A list of dictionaries containing document-relevance
			judgements - Refer cran_qrels.json for the structure of each
			dictionary
		arg4 : int
			The k value

		Returns
		-------
		float
			The mean precision value as a number between 0 and 1
		"""

		meanPrecision = -1

		# Variable to accumulate precision scores across all queries
		total_precision = 0.0

		# Total number of queries
		num_queries = len(query_ids)

		# Iterate over each query using index
		for i in range(num_queries):

			# Extract ground truth relevant doc IDs for this query from qrels
			true_doc_IDs = [int(entry["id"]) for entry in qrels
							if int(entry["query_num"]) == int(query_ids[i])]

			# Compute precision at k for the current query
			query_precision = self.queryPrecision(doc_IDs_ordered[i], query_ids[i], true_doc_IDs, k)

			# Skip this query if precision computation was invalid
			if query_precision == -1:
				continue

			# Add current query precision to the running total
			total_precision += query_precision

		# Average the total precision over all queries
		meanPrecision = total_precision / num_queries

		return meanPrecision


	def queryRecall(self, query_doc_IDs_ordered, query_id, true_doc_IDs, k):
		"""
		Computation of recall of the Information Retrieval System
		at a given value of k for a single query

		Parameters
		----------
		arg1 : list
			A list of integers denoting the IDs of documents in
			their predicted order of relevance to a query
		arg2 : int
			The ID of the query in question
		arg3 : list
			The list of IDs of documents relevant to the query (ground truth)
		arg4 : int
			The k value

		Returns
		-------
		float
			The recall value as a number between 0 and 1
		"""

		# Compute the total number of documents retrieved
		num_docs = len(query_doc_IDs_ordered)

		# Check if the value of k is valid
		if k > num_docs:
			print("Insufficient documents retrieved for given k")
			return -1

		# Total number of truly relevant documents for this query
		num_relevant_docs = len(true_doc_IDs)

		# Edge case: no relevant documents exist
		if num_relevant_docs == 0:
			return 0

		# Count how many of the top k retrieved documents are relevant
		num_retrieved_relevant = 0
		for doc_id in query_doc_IDs_ordered[:k]:
			if int(doc_id) in true_doc_IDs:
				num_retrieved_relevant += 1

		# Recall = relevant retrieved / total relevant
		recall = num_retrieved_relevant / num_relevant_docs

		return recall


	def meanRecall(self, doc_IDs_ordered, query_ids, qrels, k):
		"""
		Computation of recall of the Information Retrieval System
		at a given value of k, averaged over all the queries

		Parameters
		----------
		arg1 : list
			A list of lists of integers where the ith sub-list is a list of IDs
			of documents in their predicted order of relevance to the ith query
		arg2 : list
			A list of IDs of the queries for which the documents are ordered
		arg3 : list
			A list of dictionaries containing document-relevance
			judgements - Refer cran_qrels.json for the structure of each
			dictionary
		arg4 : int
			The k value

		Returns
		-------
		float
			The mean recall value as a number between 0 and 1
		"""

		meanRecall = -1

		# Variable to accumulate recall scores across all queries
		total_recall = 0.0

		# Total number of queries
		num_queries = len(query_ids)

		# Iterate over each query using index
		for i in range(num_queries):

			# Extract ground truth relevant doc IDs for this query from qrels
			true_doc_IDs = [int(entry["id"]) for entry in qrels
							if int(entry["query_num"]) == int(query_ids[i])]

			# Compute recall at k for the current query
			query_recall = self.queryRecall(doc_IDs_ordered[i], query_ids[i], true_doc_IDs, k)

			# Skip this query if recall computation was invalid
			if query_recall == -1:
				continue

			# Add current query recall to the running total
			total_recall += query_recall

		# Average the total recall over all queries
		meanRecall = total_recall / num_queries

		return meanRecall


	def queryFscore(self, query_doc_IDs_ordered, query_id, true_doc_IDs, k):
		"""
		Computation of fscore of the Information Retrieval System
		at a given value of k for a single query

		Parameters
		----------
		arg1 : list
			A list of integers denoting the IDs of documents in
			their predicted order of relevance to a query
		arg2 : int
			The ID of the query in question
		arg3 : list
			The list of IDs of documents relevant to the query (ground truth)
		arg4 : int
			The k value

		Returns
		-------
		float
			The fscore value as a number between 0 and 1
		"""

		# Beta value for F-score (0.5 weights precision more than recall)
		beta = 0.5

		# Get precision and recall at k for this query
		precision = self.queryPrecision(query_doc_IDs_ordered, query_id, true_doc_IDs, k)
		recall = self.queryRecall(query_doc_IDs_ordered, query_id, true_doc_IDs, k)

		# If either metric is invalid, return -1
		if precision == -1 or recall == -1:
			return -1

		# Denominator of F-score formula
		denominator = (beta ** 2 * precision) + recall

		# Avoid division by zero when both precision and recall are 0
		if denominator == 0:
			return 0

		# Compute F-beta score
		fscore = (1 + beta ** 2) * (precision * recall) / denominator

		return fscore


	def meanFscore(self, doc_IDs_ordered, query_ids, qrels, k):
		"""
		Computation of fscore of the Information Retrieval System
		at a given value of k, averaged over all the queries

		Parameters
		----------
		arg1 : list
			A list of lists of integers where the ith sub-list is a list of IDs
			of documents in their predicted order of relevance to the ith query
		arg2 : list
			A list of IDs of the queries for which the documents are ordered
		arg3 : list
			A list of dictionaries containing document-relevance
			judgements - Refer cran_qrels.json for the structure of each
			dictionary
		arg4 : int
			The k value

		Returns
		-------
		float
			The mean fscore value as a number between 0 and 1
		"""

		meanFscore = -1

		# Variable to accumulate fscore across all queries
		total_fscore = 0.0

		# Total number of queries
		num_queries = len(query_ids)

		# Iterate over each query using index
		for i in range(num_queries):

			# Extract ground truth relevant doc IDs for this query from qrels
			true_doc_IDs = [int(entry["id"]) for entry in qrels
							if int(entry["query_num"]) == int(query_ids[i])]

			# Compute fscore at k for the current query
			query_fscore = self.queryFscore(doc_IDs_ordered[i], query_ids[i], true_doc_IDs, k)

			# Skip this query if fscore computation was invalid
			if query_fscore == -1:
				continue

			# Add current query fscore to the running total
			total_fscore += query_fscore

		# Average the total fscore over all queries
		meanFscore = total_fscore / num_queries

		return meanFscore


	def queryNDCG(self, query_doc_IDs_ordered, query_id, true_doc_IDs, k):
		"""
		Computation of nDCG of the Information Retrieval System
		at given value of k for a single query

		Parameters
		----------
		arg1 : list
			A list of integers denoting the IDs of documents in
			their predicted order of relevance to a query
		arg2 : int
			The ID of the query in question
		arg3 : list
			The list of IDs of documents relevant to the query (ground truth)
		arg4 : int
			The k value

		Returns
		-------
		float
			The nDCG value as a number between 0 and 1
		"""

		# Build a mapping of doc_id to relevance score for this query
		# relevance = 5 - position (higher position means lower relevance)
		rel_scores = {}
		for doc in true_doc_IDs:
			if int(doc["query_num"]) == int(query_id):
				rel_scores[int(doc["id"])] = 5 - int(doc["position"])

		# Compute DCG at k using the retrieved document order
		dcg = 0.0
		for rank in range(1, k + 1):
			if rank > len(query_doc_IDs_ordered):
				break
			doc_id = int(query_doc_IDs_ordered[rank - 1])
			if doc_id in rel_scores:
				# Standard DCG formula: (2^rel - 1) / log2(rank + 1)
				dcg += (2 ** rel_scores[doc_id] - 1) / math.log2(rank + 1)

		# Compute IDCG at k using ideal ordering of relevance scores
		ideal_scores = sorted(rel_scores.values(), reverse=True)
		idcg = 0.0
		for rank in range(1, min(k, len(ideal_scores)) + 1):
			idcg += (2 ** ideal_scores[rank - 1] - 1) / math.log2(rank + 1)

		# Avoid division by zero
		if idcg == 0:
			return -1

		# nDCG is the ratio of actual to ideal DCG
		nDCG = dcg / idcg

		return nDCG


	def meanNDCG(self, doc_IDs_ordered, query_ids, qrels, k):
		"""
		Computation of nDCG of the Information Retrieval System
		at a given value of k, averaged over all the queries

		Parameters
		----------
		arg1 : list
			A list of lists of integers where the ith sub-list is a list of IDs
			of documents in their predicted order of relevance to the ith query
		arg2 : list
			A list of IDs of the queries for which the documents are ordered
		arg3 : list
			A list of dictionaries containing document-relevance
			judgements - Refer cran_qrels.json for the structure of each
			dictionary
		arg4 : int
			The k value

		Returns
		-------
		float
			The mean nDCG value as a number between 0 and 1
		"""

		meanNDCG = -1

		# Variable to accumulate nDCG scores across all queries
		total_ndcg = 0.0

		# Total number of queries
		num_queries = len(query_ids)

		# Iterate over each query using index
		for i in range(num_queries):

			# Compute nDCG at k for the current query
			# Pass full qrels since queryNDCG filters by query_id internally
			query_ndcg = self.queryNDCG(doc_IDs_ordered[i], int(query_ids[i]), qrels, k)

			# Skip this query if nDCG computation was invalid
			if query_ndcg == -1:
				continue

			# Add current query nDCG to the running total
			total_ndcg += query_ndcg

		# Average the total nDCG over all queries
		meanNDCG = total_ndcg / num_queries

		return meanNDCG


	def queryAveragePrecision(self, query_doc_IDs_ordered, query_id, true_doc_IDs, k):
		"""
		Computation of average precision of the Information Retrieval System
		at a given value of k for a single query (the average of precision@i
		values for i such that the ith document is truly relevant)

		Parameters
		----------
		arg1 : list
			A list of integers denoting the IDs of documents in
			their predicted order of relevance to a query
		arg2 : int
			The ID of the query in question
		arg3 : list
			The list of IDs of documents relevant to the query (ground truth)
		arg4 : int
			The k value

		Returns
		-------
		float
			The average precision value as a number between 0 and 1
		"""

		# Return -1 if no relevant documents exist
		if len(true_doc_IDs) == 0:
			return -1

		# Accumulate precision at each rank where a relevant doc is found
		hits = 0
		total_precision = 0.0

		for rank in range(1, k + 1):

			if rank > len(query_doc_IDs_ordered):
				break

			doc_id = int(query_doc_IDs_ordered[rank - 1])

			# Only consider rank positions where document is relevant
			if doc_id in true_doc_IDs:
				hits += 1
				# Call queryPrecision at current rank
				total_precision += self.queryPrecision(query_doc_IDs_ordered, query_id, true_doc_IDs, rank)

		# No relevant documents found in top k
		if hits == 0:
			return 0

		# Average precision over total number of relevant documents
		avgPrecision = total_precision / len(true_doc_IDs)

		return avgPrecision


	def averagePrecision(self, doc_IDs_ordered, query_ids, q_rels, k):
		"""
		Computation of AP of the Information Retrieval System
		at given value of k, averaged over all the queries

		Parameters
		----------
		arg1 : list
			A list of lists of integers where the ith sub-list is a list of IDs
			of documents in their predicted order of relevance to the ith query
		arg2 : list
			A list of IDs of the queries
		arg3 : list
			A list of dictionaries containing document-relevance
			judgements - Refer cran_qrels.json for the structure of each
			dictionary
		arg4 : int
			The k value

		Returns
		-------
		float
			The AP value as a number between 0 and 1
		"""

		averagePrecision = -1

		# Variable to accumulate average precision scores across all queries
		total_ap = 0.0

		# Total number of queries
		num_queries = len(query_ids)

		# Iterate over each query using index
		for i in range(num_queries):

			# Extract ground truth relevant doc IDs for this query from qrels
			true_doc_IDs = [int(entry["id"]) for entry in q_rels
							if int(entry["query_num"]) == int(query_ids[i])]

			# Compute average precision at k for the current query
			ap = self.queryAveragePrecision(doc_IDs_ordered[i], query_ids[i], true_doc_IDs, k)

			# Skip this query if average precision computation was invalid
			if ap == -1:
				continue

			# Add current query average precision to the running total
			total_ap += ap

		# Average the total AP over all queries
		averagePrecision = total_ap / num_queries

		return averagePrecision


	def meanAveragePrecision(self, doc_IDs_ordered, query_ids, qrels):
		"""
		Computation of global MAP of the Information Retrieval System
		averaged over all the queries, using full retrieved list length
		"""
		meanAveragePrecision = -1
		total_ap = 0.0
		num_queries = len(query_ids)

		for i in range(num_queries):
			true_doc_IDs = [int(entry["id"]) for entry in qrels
							if int(entry["query_num"]) == int(query_ids[i])]
			
			# Pass full length of ranked list to averagePrecision
			k = len(doc_IDs_ordered[i])
			ap = self.queryAveragePrecision(doc_IDs_ordered[i], query_ids[i], true_doc_IDs, k)
			
			if ap == -1:
				continue
				
			total_ap += ap

		meanAveragePrecision = total_ap / num_queries
		return meanAveragePrecision


	def queryReciprocalRank(self, query_doc_IDs_ordered, query_id, true_doc_IDs):
		"""
		Computation of reciprocal rank for a single query

		Parameters
		----------
		arg1 : list
			Ranked list of document IDs
		arg2 : int
			Query ID
		arg3 : list
			List of relevant document IDs

		Returns
		-------
		float
			Reciprocal rank value
		"""

		# Iterate through all retrieved documents to find first relevant one
		for rank in range(1, len(query_doc_IDs_ordered) + 1):

			# Check if document at current rank is relevant
			if int(query_doc_IDs_ordered[rank - 1]) in true_doc_IDs:
				# Reciprocal rank is 1 divided by rank of first relevant document
				reciprocalRank = 1 / rank
				return reciprocalRank

		# No relevant document found
		return 0


	def meanReciprocalRank(self, doc_IDs_ordered, query_ids, qrels):
		"""
		Computation of Mean Reciprocal Rank (MRR)
		averaged over all queries

		Parameters
		----------
		arg1 : list
			List of ranked document lists
		arg2 : list
			Query IDs
		arg3 : list
			Relevance judgments

		Returns
		-------
		float
			MRR value
		"""

		meanReciprocalRank = -1

		# Variable to accumulate reciprocal rank scores across all queries
		total_rr = 0.0

		# Total number of queries
		num_queries = len(query_ids)

		# Iterate over each query using index
		for i in range(num_queries):

			# Extract ground truth relevant doc IDs for this query from qrels
			true_doc_IDs = [int(entry["id"]) for entry in qrels
							if int(entry["query_num"]) == int(query_ids[i])]

			# Compute reciprocal rank for the current query
			rr = self.queryReciprocalRank(doc_IDs_ordered[i], query_ids[i], true_doc_IDs)

			# Skip this query if reciprocal rank computation was invalid
			if rr == -1:
				continue

			# Add current query reciprocal rank to the running total
			total_rr += rr

		# Average the total reciprocal rank over all queries
		meanReciprocalRank = total_rr / num_queries

		return meanReciprocalRank