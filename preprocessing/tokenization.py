from util import *

from nltk.tokenize import TreebankWordTokenizer
import spacy
import re

class Tokenization():

	def naive(self, text):
		

		tokenizedText = None

		tokenizedText = [[token.lower() for token in re.findall(r'\w+|[.,!?;]', sentence)] for sentence in text]

		return tokenizedText

	def pennTreeBank(self, text):
		

		tokenizedText = None

		tokenizer = TreebankWordTokenizer()
		tokenizedText = [[token.lower() for token in tokenizer.tokenize(sentence)] for sentence in text]

		return tokenizedText

	def spacyTokenizer(self, text):
		

		tokenizedText = None

		nlp = spacy.load("en_core_web_sm")
		tokenizedText = [[token.text.lower() for token in nlp(sentence)] for sentence in text]

		return tokenizedText

if __name__ == "__main__":
	text = ["Hello world!", "This is a test.", "Do you like it?", "I hope so."]
	tokenizer = Tokenization()
	print(tokenizer.naive(text))
	print(tokenizer.pennTreeBank(text))
	print(tokenizer.spacyTokenizer(text))