"""
Run main.py first:
    python main.py -dataset cranfield/ -out_folder output/

Then run:
    python test/part4.py -dataset cranfield/ -out_folder output/
"""

import sys
import os
import json
import argparse

sys.path.append(
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)

from informationRetrieval import InformationRetrieval


parser = argparse.ArgumentParser()

parser.add_argument(
    "-dataset",
    default="cranfield/"
)

parser.add_argument(
    "-out_folder",
    default="output/"
)

args = parser.parse_args()


docs_json = json.load(
    open(
        os.path.join(
            args.dataset,
            "cran_docs.json"
        )
    )
)

qrels = json.load(
    open(
        os.path.join(
            args.dataset,
            "cran_qrels.json"
        )
    )
)

queries_json = json.load(
    open(
        os.path.join(
            args.dataset,
            "cran_queries.json"
        )
    )
)

processed_docs = json.load(
    open(
        os.path.join(
            args.out_folder,
            "stopword_removed_docs.txt"
        )
    )
)

processed_queries = json.load(
    open(
        os.path.join(
            args.out_folder,
            "stopword_removed_queries.txt"
        )
    )
)

doc_ids = [d["id"] for d in docs_json]

num_queries = len(queries_json)


ir = InformationRetrieval()

ir.buildIndex(
    processed_docs,
    doc_ids
)

all_ranked = ir.rank(processed_queries)


def get_relevant(query_id):

    return [
        int(e["id"])
        for e in qrels
        if int(e["query_num"]) == int(query_id)
    ]


def get_title(doc_id):

    for d in docs_json:

        if d["id"] == doc_id:
            return d["title"]


def precision_at_k(ranked, relevant, k):

    return (
        sum(
            1
            for d in ranked[:k]
            if d in relevant
        ) / k
    )


raw_vocab = set(
    w
    for d in docs_json
    for w in d["body"].lower().split()
)


print("\n--- Queries with Precision@10 = 0 ---\n")

shown = 0

for i in range(num_queries):

    if shown == 3:
        break

    qid = queries_json[i]["query number"]

    relevant = get_relevant(qid)

    if not relevant:
        continue

    ranked = all_ranked[i]

    if precision_at_k(ranked, relevant, 10) == 0:

        print(f"Q{qid}: {queries_json[i]['query']}")

        print(f"  top-5 retrieved : {ranked[:5]}")

        print(f"  relevant docs   : {relevant[:5]}")

        print()

        shown += 1


print("\n--- Queries with OOV terms ---\n")

shown = 0

for i in range(num_queries):

    if shown == 3:
        break

    raw_terms = (
        queries_json[i]["query"]
        .lower()
        .replace(".", "")
        .replace(",", "")
        .split()
    )

    oov = [
        t
        for t in raw_terms
        if t not in raw_vocab
    ]

    if oov:

        print(
            f"Q{queries_json[i]['query number']}: "
            f"{queries_json[i]['query']}"
        )

        print(f"  OOV terms           : {oov}")

        print(
            f"  after preprocessing : "
            f"{processed_queries[i]}"
        )

        print()

        shown += 1


print("\n--- Relevant docs ranked below position 100 ---\n")

shown = 0

for i in range(num_queries):

    if shown == 3:
        break

    qid = queries_json[i]["query number"]

    relevant = get_relevant(qid)

    if not relevant:
        continue

    ranked = all_ranked[i]

    low = [
        (d, ranked.index(d) + 1)
        for d in relevant
        if d in ranked and ranked.index(d) + 1 > 100
    ]

    if low:

        print(f"Q{qid}: {queries_json[i]['query']}")

        for doc_id, rank in sorted(
            low,
            key=lambda x: x[1],
            reverse=True
        )[:2]:

            print(
                f"  Doc {doc_id} "
                f"(rank {rank}): "
                f"{get_title(doc_id)}"
            )

        print()

        shown += 1