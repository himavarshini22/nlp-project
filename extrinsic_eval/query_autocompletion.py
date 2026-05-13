import os
import json
import pickle
from collections import defaultdict, Counter


class QueryAutoCompletion:

	def __init__(self, config):
		
		self.n = config.get("n", 3)
		
		self.predict_k = config.get("predict_k", 5)
		
		self.weights_file = config.get("weights_file", "models/ngram_weights.pkl")
		
		self.ngrams = None

	def train(self, queries):

		print(f"\n[AutoComplete] Training {self.n}-gram model on {len(queries)} queries")

		self.ngrams = defaultdict(Counter)

		num_queries = len(queries)

		for i in range(num_queries):

			tokens = queries[i].lower().strip().split()

			padded = ["<s>"] * (self.n - 1) + tokens

			for j in range(len(padded) - self.n + 1):

				
				context  = tuple(padded[j: j + self.n - 1])
				
				next_word = padded[j + self.n - 1]

				self.ngrams[context][next_word] += 1

		print(f"[AutoComplete] N-gram contexts learned: {len(self.ngrams)}")

		
		os.makedirs(os.path.dirname(self.weights_file), exist_ok=True)
		with open(self.weights_file, "wb") as f:
			pickle.dump({
				"ngrams"  : self.ngrams,
				"n"       : self.n,
				"predict_k": self.predict_k,
			}, f)

		print(f"[AutoComplete] Weights saved to {self.weights_file}")

	def load(self):

		with open(self.weights_file, "rb") as f:
			saved          = pickle.load(f)

		self.ngrams    = saved["ngrams"]
		self.n         = saved["n"]
		self.predict_k = saved["predict_k"]

		print(f"[AutoComplete] Loaded {self.n}-gram model from {self.weights_file}")

	def predictNextWord(self, context_tokens):

		
		for size in range(self.n - 1, 0, -1):

			
			context = tuple(context_tokens[-size:])

			if context in self.ngrams:
				
				next_word = self.ngrams[context].most_common(1)[0][0]
				return next_word

		return None

	def complete(self, incomplete_query):
		

		tokens = incomplete_query.lower().strip().split()

		
		for _ in range(self.predict_k):

			next_word = self.predictNextWord(tokens)

			
			if next_word is None or next_word == "<s>":
				break

			tokens.append(next_word)

		return " ".join(tokens)

	def build(self, queries):
		

		if os.path.exists(self.weights_file):
			self.load()
		else:
			self.train(queries)