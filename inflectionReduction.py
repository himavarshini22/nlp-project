from util import *

# Add your import statements here
# (Students may import required libraries such as nltk, WordNetLemmatizer, PorterStemmer, etc.)
from nltk.stem import PorterStemmer
from nltk.stem import WordNetLemmatizer

class InflectionReduction:

	def porterStemmer(self, text):
		"""
		Inflection Reduction using Porter Stemmer

		Parameters
		----------
		arg1 : list
			A list of lists where each sub-list is a sequence of tokens
			representing a sentence

		Returns
		-------
		list
			A list of lists where each sub-list is a sequence of
			stemmed tokens representing a sentence
		"""

		reducedText = None

		# Fill in code here
		porter_stemmmer = PorterStemmer()
		reducedText = [[porter_stemmmer.stem(token) for token in sentence] for sentence in text]

		return reducedText



	def wordnetLemmatizer(self, text):
		"""
		Inflection Reduction using WordNet Lemmatizer

		Parameters
		----------
		arg1 : list
			A list of lists where each sub-list is a sequence of tokens
			representing a sentence

		Returns
		-------
		list
			A list of lists where each sub-list is a sequence of
			lemmatized tokens representing a sentence
		"""

		reducedText = None

		# Fill in code here
		wordnet_lemmatizer = WordNetLemmatizer()
		reducedText = [[wordnet_lemmatizer.lemmatize(token) for token in sentence] for sentence in text]

		return reducedText



	def reduce(self, text, method="porter"):
		"""
		Wrapper function for inflection reduction.
		Students may choose which method to call
		or extend this function to support both options.
		"""

		reducedText = None

		# Fill in code here
		if method == "porter":
			reducedText = self.porterStemmer(text)
		elif method == "wordnet":
			reducedText = self.wordnetLemmatizer(text)

		return reducedText


if __name__ == "__main__":
	text = [["running", "runs", "ran"], ["better", "best"]]
	reducer = InflectionReduction()
	print(reducer.porterStemmer(text))
	print(reducer.wordnetLemmatizer(text))