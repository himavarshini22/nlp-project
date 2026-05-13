from util import *

from nltk.corpus import stopwords
import json

punkt_stopwords = set(stopwords.words('english'))

class StopwordRemoval():

	def fromList(self, text):
		

		stopwordRemovedText = None

		stopwordRemovedText = [[token for token in sentence if token not in punkt_stopwords] for sentence in text]

		return stopwordRemovedText
	
	def corpus(self, text, corpus_stopwords):
		

		stopwordRemovedText = None

		stopwordRemovedText = [[token for token in sentence if token not in corpus_stopwords] for sentence in text]

		return stopwordRemovedText

if __name__ == "__main__":
	text = [["this", "is", "a", "test", "."], ["do", "you", "like", "it", "?"]]
	stopword_removal = StopwordRemoval()
	print(stopword_removal.punkt(text))
	corpus_stopwords = json.load(open("template_code_part1/stopwords_cranfiled.json", "r"))
	print(stopword_removal.corpus(text, corpus_stopwords=corpus_stopwords))

	