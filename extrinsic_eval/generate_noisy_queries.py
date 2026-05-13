
"""
Run:
    python3 extrinsic_eval/generate_noisy_queries.py -dataset cranfield/ -config config.yaml
"""

import json
import random
import argparse
import os
import yaml


def swap_adjacent_chars(word):
	# Swap two adjacent characters — e.g. "heat" → "haet"
	if len(word) < 2:
		return word
	i     = random.randint(0, len(word) - 2)
	chars = list(word)
	chars[i], chars[i + 1] = chars[i + 1], chars[i]
	return "".join(chars)


def delete_char(word):
	# Delete a random character — e.g. "flight" → "flght"
	if len(word) < 2:
		return word
	i = random.randint(0, len(word) - 1)
	return word[:i] + word[i + 1:]


def insert_char(word):
	# Insert a nearby keyboard character — e.g. "flow" → "fllow"
	keyboard_neighbors = {
		'a': 'sq', 'b': 'vn', 'c': 'xv', 'd': 'sf', 'e': 'wr',
		'f': 'dg', 'g': 'fh', 'h': 'gj', 'i': 'uo', 'j': 'hk',
		'k': 'jl', 'l': 'k',  'm': 'n',  'n': 'mb', 'o': 'ip',
		'p': 'o',  'q': 'w',  'r': 'et', 's': 'ad', 't': 'ry',
		'u': 'yi', 'v': 'cb', 'w': 'qe', 'x': 'zc', 'y': 'tu',
		'z': 'x'
	}
	i    = random.randint(0, len(word) - 1)
	char = word[i].lower()
	if char in keyboard_neighbors:
		insert = random.choice(keyboard_neighbors[char])
	else:
		insert = char
	return word[:i] + insert + word[i:]


def replace_char(word):
	# Replace a character with a nearby keyboard character — e.g. "speed" → "spred"
	keyboard_neighbors = {
		'a': 'sq', 'b': 'vn', 'c': 'xv', 'd': 'sf', 'e': 'wr',
		'f': 'dg', 'g': 'fh', 'h': 'gj', 'i': 'uo', 'j': 'hk',
		'k': 'jl', 'l': 'k',  'm': 'n',  'n': 'mb', 'o': 'ip',
		'p': 'o',  'q': 'w',  'r': 'et', 's': 'ad', 't': 'ry',
		'u': 'yi', 'v': 'cb', 'w': 'qe', 'x': 'zc', 'y': 'tu',
		'z': 'x'
	}
	i    = random.randint(0, len(word) - 1)
	char = word[i].lower()
	if char in keyboard_neighbors:
		replacement = random.choice(keyboard_neighbors[char])
		return word[:i] + replacement + word[i + 1:]
	return word


def introduce_noise(word):
	# Randomly pick one type of spelling error
	error_type = random.choice(["swap", "delete", "insert", "replace"])
	if error_type == "swap":
		return swap_adjacent_chars(word)
	elif error_type == "delete":
		return delete_char(word)
	elif error_type == "insert":
		return insert_char(word)
	else:
		return replace_char(word)


def noisify_query(query, noise_rate):

	words       = query.split()
	noisy_words = []

	for word in words:
		# Skip short words and punctuation
		if len(word) <= 2 or not word.isalpha():
			noisy_words.append(word)
			continue

		# Introduce error with probability = noise_rate
		if random.random() < noise_rate:
			noisy_words.append(introduce_noise(word))
		else:
			noisy_words.append(word)

	return " ".join(noisy_words)


if __name__ == "__main__":

	parser = argparse.ArgumentParser()
	parser.add_argument("-dataset", default="cranfield/")
	parser.add_argument("-config",  default="config.yaml")
	args = parser.parse_args()

	# Load noise rate from config.yaml
	config     = yaml.safe_load(open(args.config, "r"))
	noise_rate = config.get("extrinsic_eval", {}).get("noise_rate", 0.2)
	seed       = config.get("extrinsic_eval", {}).get("seed", 42)

	random.seed(seed)

	# Load original queries
	queries     = json.load(open(os.path.join(args.dataset, "cran_queries.json")))
	num_queries = len(queries)

	# Generate noisy queries in same format as cran_queries.json
	noisy_queries = []

	for i in range(num_queries):
		noisy_queries.append({
			"query number": queries[i]["query number"],
			"query"       : noisify_query(queries[i]["query"], noise_rate)
		})

	# Save to cranfield/ folder — same location as original
	out_path = os.path.join(args.dataset, "cran_queries_noisy.json")
	json.dump(noisy_queries, open(out_path, "w"), indent=2)

	print(f"Generated {num_queries} noisy queries (noise_rate={noise_rate})")
	print(f"Saved to: {out_path}\n")
	print("--- Sample ---\n")

	for i in range(3):
		print(f"Original : {queries[i]['query']}")
		print(f"Noisy    : {noisy_queries[i]['query']}")
		print()