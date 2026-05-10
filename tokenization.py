from util import *

# Add your import statements here
# (Students may import required libraries such as nltk, spacy, re, etc.)
from nltk.tokenize import TreebankWordTokenizer
import spacy
import re


class Tokenization():

	def naive(self, text):
		"""
		Tokenization using a Naive Approach

		Parameters
		----------
		arg1 : list
			A list of strings where each string is a single sentence

		Returns
		-------
		list
			A list of lists where each sub-list is a sequence of tokens
		"""

		tokenizedText = None

		# Fill in code here
		tokenizedText = [[token.lower() for token in re.findall(r'\w+|[.,!?;]', sentence)] for sentence in text]

		return tokenizedText



	def pennTreeBank(self, text):
		"""
		Tokenization using the Penn Tree Bank Tokenizer

		Parameters
		----------
		arg1 : list
			A list of strings where each string is a single sentence

		Returns
		-------
		list
			A list of lists where each sub-list is a sequence of tokens
		"""

		tokenizedText = None

		# Fill in code here
		tokenizer = TreebankWordTokenizer()
		tokenizedText = [[token.lower() for token in tokenizer.tokenize(sentence)] for sentence in text]

		return tokenizedText



	def spacyTokenizer(self, text):
		"""
		Tokenization using spaCy

		Parameters
		----------
		arg1 : list
			A list of strings where each string is a single sentence

		Returns
		-------
		list
			A list of lists where each sub-list is a sequence of tokens
		"""

		tokenizedText = None

		# Fill in code here
		nlp = spacy.load("en_core_web_sm")
		tokenizedText = [[token.text.lower() for token in nlp(sentence)] for sentence in text]

		return tokenizedText


if __name__ == "__main__":
	# You can test your code here
	text = ["Hello world!", "This is a test.", "Do you like it?", "I hope so."]
	tokenizer = Tokenization()
	print(tokenizer.naive(text))
	print(tokenizer.pennTreeBank(text))
	print(tokenizer.spacyTokenizer(text))