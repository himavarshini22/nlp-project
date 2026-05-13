import os
import json
import pickle
from collections import defaultdict, Counter


class QueryAutoCompletion:

	def __init__(self, config):
		# n for n-gram — how many words to look back for prediction
		self.n = config.get("n", 3)
		# number of words to predict/complete
		self.predict_k = config.get("predict_k", 5)
		# where to save/load trained n-gram model
		self.weights_file = config.get("weights_file", "models/ngram_weights.pkl")
		# n-gram frequency table
		self.ngrams = None

	def train(self, queries):
		"""
		Builds an N-gram language model from the Cranfield queries.

		For each query, we slide a window of size n and count
		how often each (n-1)-gram is followed by each next word.

		Parameters
		----------
		queries : list
			List of raw query strings
		"""

		print(f"\n[AutoComplete] Training {self.n}-gram model on {len(queries)} queries...")

		# ngrams[context_tuple] = Counter of next words
		# context = tuple of last (n-1) words
		self.ngrams = defaultdict(Counter)

		num_queries = len(queries)

		for i in range(num_queries):

			# Tokenize query into words
			tokens = queries[i].lower().strip().split()

			# Pad with start tokens so we can predict first words too
			padded = ["<s>"] * (self.n - 1) + tokens

			# Slide window of size n across padded tokens
			for j in range(len(padded) - self.n + 1):

				# Context = first (n-1) tokens in window
				context  = tuple(padded[j: j + self.n - 1])
				# Next word = last token in window
				next_word = padded[j + self.n - 1]

				self.ngrams[context][next_word] += 1

		print(f"[AutoComplete] N-gram contexts learned: {len(self.ngrams)}")

		# Save to disk
		os.makedirs(os.path.dirname(self.weights_file), exist_ok=True)
		with open(self.weights_file, "wb") as f:
			pickle.dump({
				"ngrams"  : self.ngrams,
				"n"       : self.n,
				"predict_k": self.predict_k,
			}, f)

		print(f"[AutoComplete] Weights saved to {self.weights_file}")

	def load(self):
		"""
		Loads trained n-gram model from disk.
		"""

		with open(self.weights_file, "rb") as f:
			saved          = pickle.load(f)

		self.ngrams    = saved["ngrams"]
		self.n         = saved["n"]
		self.predict_k = saved["predict_k"]

		print(f"[AutoComplete] Loaded {self.n}-gram model from {self.weights_file}")

	def predictNextWord(self, context_tokens):
		"""
		Predicts the most likely next word given context tokens.

		Uses backoff — if (n-1)-gram not found, tries (n-2)-gram, and so on.

		Parameters
		----------
		context_tokens : list
			List of previous words (context)

		Returns
		-------
		str or None
			Most likely next word, or None if no prediction possible
		"""

		# Try from largest context down to unigram
		for size in range(self.n - 1, 0, -1):

			# Take last `size` tokens as context
			context = tuple(context_tokens[-size:])

			if context in self.ngrams:
				# Return most common next word for this context
				next_word = self.ngrams[context].most_common(1)[0][0]
				return next_word

		return None

	def complete(self, incomplete_query):
		"""
		Completes an incomplete query by predicting the next predict_k words.

		Parameters
		----------
		incomplete_query : str
			Partial query typed by the user

		Returns
		-------
		str
			Completed query with predicted words appended
		"""

		tokens = incomplete_query.lower().strip().split()

		# Predict next predict_k words one at a time
		for _ in range(self.predict_k):

			next_word = self.predictNextWord(tokens)

			# Stop if no prediction or end of sentence
			if next_word is None or next_word == "<s>":
				break

			tokens.append(next_word)

		return " ".join(tokens)

	def build(self, queries):
		"""
		Loads model if already trained, otherwise trains from scratch.

		Parameters
		----------
		queries : list
			List of raw query strings from cran_queries.json
		"""

		if os.path.exists(self.weights_file):
			self.load()
		else:
			self.train(queries)