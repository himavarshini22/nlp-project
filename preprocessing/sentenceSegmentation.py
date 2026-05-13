from util import *

import re
import nltk
import spacy
from nltk.tokenize import sent_tokenize

class SentenceSegmentation():

	def __init__(self):
		self.nlp = spacy.load("en_core_web_sm")

	def naive(self, text):
		

		segmentedText = None

		segmentedText = re.split(r'(?<=[.!?]) +', text)

		return segmentedText

	def punkt(self, text):
		

		segmentedText = None

		segmentedText = sent_tokenize(text)

		return segmentedText

	def spacySegmenter(self, text):
		

		segmentedText = None

		segmentedText = [sent.text for sent in self.nlp(text).sents]
		return segmentedText

if __name__ == "__main__":
	text = "Hello world! This is a test. Do you like it? I hope so."
	segmenter = SentenceSegmentation()
	print(segmenter.naive(text))
	print(segmenter.punkt(text))
	print(segmenter.spacySegmenter(text))