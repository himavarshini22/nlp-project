import json
from collections import Counter
from nltk.metrics.distance import edit_distance


class SpellingCorrection:

    def __init__(self, docs_path="results/tokenized_docs.txt"):

        # Load the tokenized documents
        with open(docs_path, "r") as f:
            docs = json.load(f)

        # Building Vocabulary and frequency
        self.vocab = set()
        self.word_freq = Counter()

        for doc in docs:
            for sentence in doc:
                for word in sentence:

                    self.vocab.add(word)
                    self.word_freq[word] += 1

        # Building bigram index
        self.bigram_index = {}

        for word in self.vocab:

            bigrams = self.get_bigrams(word)

            for b_g in bigrams:

                if b_g not in self.bigram_index:
                    self.bigram_index[b_g] = set()

                self.bigram_index[b_g].add(word)


    def get_bigrams(self, word):

        bigrams = set()

        for i in range(len(word) - 1):
            bigrams.add(word[i:i+2])

        return bigrams

 

    def get_candidates(self, word):

        word_bigrams = self.get_bigrams(word)

        candidate_freq = {}

        for b_g in word_bigrams:

            if b_g in self.bigram_index:

                for candidate in self.bigram_index[b_g]:

                    if candidate not in candidate_freq:
                        candidate_freq[candidate] = 0

                    candidate_freq[candidate] += 1

        # Sort candidates by bigram overlap
        sorted_candidates = sorted(
            candidate_freq.items(),
            key=lambda x: x[1],
            reverse=True
        )

        # Return only candidate words
        return [cand for cand, _ in sorted_candidates[:10]]

  

    def correct_word(self, word):

        # Word already valid
        if word in self.vocab:
            return word

        candidates = self.get_candidates(word)

        # No candidates found
        if len(candidates) == 0:
            return word

        best_word = word
        best_distance = float('inf')
        best_freq = -1

        for cand in candidates:

            dist = edit_distance(word, cand)
            freq = self.word_freq[cand]

            # Prefer:
            # 1. smaller edit distance
            # 2. higher frequency
            if (dist < best_distance) or \
               (dist == best_distance and freq > best_freq):

                best_word = cand
                best_distance = dist
                best_freq = freq

        return best_word



    def correct(self, query):

        corrected_query = []

        for sentence in query:

            corrected_sentence = []

            for word in sentence:

                corrected_word = self.correct_word(word)

                corrected_sentence.append(corrected_word)

            corrected_query.append(corrected_sentence)

        return corrected_query