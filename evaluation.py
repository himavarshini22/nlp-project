from util import *

import math

class Evaluation():

	def queryPrecision(self, query_doc_IDs_ordered, query_id, true_doc_IDs, k):
		

		num_docs = len(query_doc_IDs_ordered)

		if k > num_docs:
			print("insufficient documents retrieved for given k")
			return -1

		num_relevant_docs = 0

		for doc_id in query_doc_IDs_ordered[:k]:
			if int(doc_id) in true_doc_IDs:
				num_relevant_docs += 1

		precision = num_relevant_docs / k

		return precision

	def meanPrecision(self, doc_IDs_ordered, query_ids, qrels, k):
		

		meanPrecision = -1

		total_precision = 0.0

		num_queries = len(query_ids)

		for i in range(num_queries):

			true_doc_IDs = [int(entry["id"]) for entry in qrels
							if int(entry["query_num"]) == int(query_ids[i])]

			query_precision = self.queryPrecision(doc_IDs_ordered[i], query_ids[i], true_doc_IDs, k)

			if query_precision == -1:
				continue

			total_precision += query_precision

		meanPrecision = total_precision / num_queries

		return meanPrecision

	def queryRecall(self, query_doc_IDs_ordered, query_id, true_doc_IDs, k):
		

		num_docs = len(query_doc_IDs_ordered)

		if k > num_docs:
			print("insufficient documents retrieved for given k")
			return -1

		num_relevant_docs = len(true_doc_IDs)

		if num_relevant_docs == 0:
			return 0

		num_retrieved_relevant = 0
		for doc_id in query_doc_IDs_ordered[:k]:
			if int(doc_id) in true_doc_IDs:
				num_retrieved_relevant += 1

		recall = num_retrieved_relevant / num_relevant_docs

		return recall

	def meanRecall(self, doc_IDs_ordered, query_ids, qrels, k):
		

		meanRecall = -1

		total_recall = 0.0

		num_queries = len(query_ids)

		for i in range(num_queries):

			true_doc_IDs = [int(entry["id"]) for entry in qrels
							if int(entry["query_num"]) == int(query_ids[i])]

			query_recall = self.queryRecall(doc_IDs_ordered[i], query_ids[i], true_doc_IDs, k)

			if query_recall == -1:
				continue

			total_recall += query_recall

		meanRecall = total_recall / num_queries

		return meanRecall

	def queryFscore(self, query_doc_IDs_ordered, query_id, true_doc_IDs, k):
		

		beta = 0.5

		precision = self.queryPrecision(query_doc_IDs_ordered, query_id, true_doc_IDs, k)
		recall = self.queryRecall(query_doc_IDs_ordered, query_id, true_doc_IDs, k)

		if precision == -1 or recall == -1:
			return -1

		denominator = (beta ** 2 * precision) + recall

		if denominator == 0:
			return 0

		fscore = (1 + beta ** 2) * (precision * recall) / denominator

		return fscore

	def meanFscore(self, doc_IDs_ordered, query_ids, qrels, k):
		

		meanFscore = -1

		total_fscore = 0.0

		num_queries = len(query_ids)

		for i in range(num_queries):

			true_doc_IDs = [int(entry["id"]) for entry in qrels
							if int(entry["query_num"]) == int(query_ids[i])]

			query_fscore = self.queryFscore(doc_IDs_ordered[i], query_ids[i], true_doc_IDs, k)

			if query_fscore == -1:
				continue

			total_fscore += query_fscore

		meanFscore = total_fscore / num_queries

		return meanFscore

	def queryNDCG(self, query_doc_IDs_ordered, query_id, true_doc_IDs, k):
		

		rel_scores = {}
		for doc in true_doc_IDs:
			if int(doc["query_num"]) == int(query_id):
				rel_scores[int(doc["id"])] = 5 - int(doc["position"])

		dcg = 0.0
		for rank in range(1, k + 1):
			if rank > len(query_doc_IDs_ordered):
				break
			doc_id = int(query_doc_IDs_ordered[rank - 1])
			if doc_id in rel_scores:
				dcg += (2 ** rel_scores[doc_id] - 1) / math.log2(rank + 1)

		ideal_scores = sorted(rel_scores.values(), reverse=True)
		idcg = 0.0
		for rank in range(1, min(k, len(ideal_scores)) + 1):
			idcg += (2 ** ideal_scores[rank - 1] - 1) / math.log2(rank + 1)

		if idcg == 0:
			return -1

		nDCG = dcg / idcg

		return nDCG

	def meanNDCG(self, doc_IDs_ordered, query_ids, qrels, k):
		

		meanNDCG = -1

		total_ndcg = 0.0

		num_queries = len(query_ids)

		for i in range(num_queries):

			query_ndcg = self.queryNDCG(doc_IDs_ordered[i], int(query_ids[i]), qrels, k)

			if query_ndcg == -1:
				continue

			total_ndcg += query_ndcg

		meanNDCG = total_ndcg / num_queries

		return meanNDCG

	def queryAveragePrecision(self, query_doc_IDs_ordered, query_id, true_doc_IDs, k):
		

		if len(true_doc_IDs) == 0:
			return -1

		hits = 0
		total_precision = 0.0

		for rank in range(1, k + 1):

			if rank > len(query_doc_IDs_ordered):
				break

			doc_id = int(query_doc_IDs_ordered[rank - 1])

			if doc_id in true_doc_IDs:
				hits += 1
				total_precision += self.queryPrecision(query_doc_IDs_ordered, query_id, true_doc_IDs, rank)

		if hits == 0:
			return 0

		avgPrecision = total_precision / len(true_doc_IDs)

		return avgPrecision

	def averagePrecision(self, doc_IDs_ordered, query_ids, q_rels, k):
		

		averagePrecision = -1

		total_ap = 0.0

		num_queries = len(query_ids)

		for i in range(num_queries):

			true_doc_IDs = [int(entry["id"]) for entry in q_rels
							if int(entry["query_num"]) == int(query_ids[i])]

			ap = self.queryAveragePrecision(doc_IDs_ordered[i], query_ids[i], true_doc_IDs, k)

			if ap == -1:
				continue

			total_ap += ap

		averagePrecision = total_ap / num_queries

		return averagePrecision

	def meanAveragePrecision(self, doc_IDs_ordered, query_ids, qrels):
		
		meanAveragePrecision = -1
		total_ap = 0.0
		num_queries = len(query_ids)

		for i in range(num_queries):
			true_doc_IDs = [int(entry["id"]) for entry in qrels
							if int(entry["query_num"]) == int(query_ids[i])]
			
			k = len(doc_IDs_ordered[i])
			ap = self.queryAveragePrecision(doc_IDs_ordered[i], query_ids[i], true_doc_IDs, k)
			
			if ap == -1:
				continue
				
			total_ap += ap

		meanAveragePrecision = total_ap / num_queries
		return meanAveragePrecision

	def queryReciprocalRank(self, query_doc_IDs_ordered, query_id, true_doc_IDs):
		

		for rank in range(1, len(query_doc_IDs_ordered) + 1):

			if int(query_doc_IDs_ordered[rank - 1]) in true_doc_IDs:
				reciprocalRank = 1 / rank
				return reciprocalRank

		return 0

	def meanReciprocalRank(self, doc_IDs_ordered, query_ids, qrels):
		

		meanReciprocalRank = -1

		total_rr = 0.0

		num_queries = len(query_ids)

		for i in range(num_queries):

			true_doc_IDs = [int(entry["id"]) for entry in qrels
							if int(entry["query_num"]) == int(query_ids[i])]

			rr = self.queryReciprocalRank(doc_IDs_ordered[i], query_ids[i], true_doc_IDs)

			if rr == -1:
				continue

			total_rr += rr

		meanReciprocalRank = total_rr / num_queries

		return meanReciprocalRank