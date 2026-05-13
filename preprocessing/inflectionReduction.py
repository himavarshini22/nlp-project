from util import *

from nltk.stem import PorterStemmer
from nltk.stem import WordNetLemmatizer

class InflectionReduction:

	def porterStemmer(self, text):
		

		reducedText = None

		porter_stemmmer = PorterStemmer()
		reducedText = [[porter_stemmmer.stem(token) for token in sentence] for sentence in text]

		return reducedText

	def wordnetLemmatizer(self, text):
		

		reducedText = None

		wordnet_lemmatizer = WordNetLemmatizer()
		reducedText = [[wordnet_lemmatizer.lemmatize(token) for token in sentence] for sentence in text]

		return reducedText

	def reduce(self, text, method="porter"):
		

		reducedText = None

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