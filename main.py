from preprocessing.sentenceSegmentation import SentenceSegmentation
from preprocessing.tokenization import Tokenization
from preprocessing.inflectionReduction import InflectionReduction
from preprocessing.stopwordRemoval import StopwordRemoval
from evaluation import Evaluation
from preprocessing.spelling_correction import SpellingCorrection
from preprocessing.query_expansion import QueryExpansion
from retrievers.retrieval_factory import get_retriever

import argparse
import json
import matplotlib.pyplot as plt
import os
import yaml
import csv

class SearchEngine:

    def __init__(self, args):
        self.args = args

        # Load config
        with open(self.args.config, 'r') as f:
            self.config = yaml.safe_load(f)

        # Create output folder if not exists
        if not os.path.exists(self.args.out_folder):
            os.makedirs(self.args.out_folder)

        self.tokenizer = Tokenization()
        self.sentenceSegmenter = SentenceSegmentation()
        self.inflectionReducer = InflectionReduction()
        self.stopwordRemover = StopwordRemoval()
        self.spellChecker = SpellingCorrection()
        self.queryExpander = QueryExpansion()

        self.informationRetriever = get_retriever(self.config.get("retrieval", {}))
        self.evaluator = Evaluation()

    def segmentSentences(self, text):
        if self.args.segmenter == "naive":
            return self.sentenceSegmenter.naive(text)
        elif self.args.segmenter == "punkt":
            return self.sentenceSegmenter.punkt(text)

    def tokenize(self, text):
        if self.args.tokenizer == "naive":
            return self.tokenizer.naive(text)
        elif self.args.tokenizer == "ptb":
            return self.tokenizer.pennTreeBank(text)

    def reduceInflection(self, text):
        return self.inflectionReducer.reduce(text)

    def removeStopwords(self, text):
        return self.stopwordRemover.fromList(text)

    def preprocessQueries(self, queries, processedDocs=None):
        # Optional Spelling Correction
        

        segmentedQueries = []
        for query in queries:
            segmentedQuery = self.segmentSentences(query)
            segmentedQueries.append(segmentedQuery)

        json.dump(segmentedQueries, open(os.path.join(self.args.out_folder, "segmented_queries.txt"), 'w'))

        tokenizedQueries = []
        for query in segmentedQueries:
            tokenizedQuery = self.tokenize(query)
            tokenizedQueries.append(tokenizedQuery)

        json.dump(tokenizedQueries, open(os.path.join(self.args.out_folder, "tokenized_queries.txt"), 'w'))

        if self.config.get("preprocessing", {}).get("spelling_correction", True):
            correctedQueries = []
            for query in tokenizedQueries:
                correctedQueries.append(self.spellChecker.correct(query))
            tokenizedQueries = correctedQueries
        json.dump(correctedQueries, open(os.path.join(self.args.out_folder, "spell_corrected_queries.txt"), 'w'))

        reducedQueries = []
        for query in tokenizedQueries:
            reducedQuery = self.reduceInflection(query)
            reducedQueries.append(reducedQuery)

        json.dump(reducedQueries, open(os.path.join(self.args.out_folder, "reduced_queries.txt"), 'w'))

        stopwordRemovedQueries = []
        for query in reducedQueries:
            stopwordRemovedQuery = self.removeStopwords(query)
            stopwordRemovedQueries.append(stopwordRemovedQuery)

        json.dump(stopwordRemovedQueries, open(os.path.join(self.args.out_folder, "stopword_removed_queries.txt"), 'w'))

        # Optional Query Expansion
        qe_config = self.config.get("preprocessing", {}).get("query_expansion", {})
        qe_enabled = qe_config.get("enabled", False) if isinstance(qe_config, dict) else qe_config
        
        if qe_enabled:
            # Recreate QueryExpander if not already matched with method
            qe_method = qe_config.get("method", "fasttext") if isinstance(qe_config, dict) else "fasttext"
            self.queryExpander.method = qe_method
            
            if qe_method == "bipartite" and processedDocs is not None:
                self.queryExpander.build_bipartite(processedDocs)
                
            expandedQueries = []
            for query in stopwordRemovedQueries:
                expandedQueries.append(self.queryExpander.expand(query))
            stopwordRemovedQueries = expandedQueries

        return stopwordRemovedQueries

    def preprocessDocs(self, docs):
        # Optional Spelling Correction
        # if self.config.get("preprocessing", {}).get("spelling_correction", False):
        #     correctedDocs = []
        #     for doc in docs:
        #         correctedDocs.append(self.spellChecker.correct(doc))
        #     docs = correctedDocs

        segmentedDocs = []
        for doc in docs:
            segmentedDoc = self.segmentSentences(doc)
            segmentedDocs.append(segmentedDoc)

        json.dump(segmentedDocs, open(os.path.join(self.args.out_folder, "segmented_docs.txt"), 'w'))

        tokenizedDocs = []
        for doc in segmentedDocs:
            tokenizedDoc = self.tokenize(doc)
            tokenizedDocs.append(tokenizedDoc)

        json.dump(tokenizedDocs, open(os.path.join(self.args.out_folder, "tokenized_docs.txt"), 'w'))

        reducedDocs = []
        for doc in tokenizedDocs:
            reducedDoc = self.reduceInflection(doc)
            reducedDocs.append(reducedDoc)

        json.dump(reducedDocs, open(os.path.join(self.args.out_folder, "reduced_docs.txt"), 'w'))

        stopwordRemovedDocs = []
        for doc in reducedDocs:
            stopwordRemovedDoc = self.removeStopwords(doc)
            stopwordRemovedDocs.append(stopwordRemovedDoc)

        json.dump(stopwordRemovedDocs, open(os.path.join(self.args.out_folder, "stopword_removed_docs.txt"), 'w'))

        return stopwordRemovedDocs

    def evaluateDataset(self):

        docs_json = json.load(open(os.path.join(self.args.dataset, "cran_docs.json"), 'r'))[:]
        doc_ids = [item["id"] for item in docs_json]
        docs = [item["body"] for item in docs_json]

        processedDocs = self.preprocessDocs(docs)

        queries_json = json.load(open(os.path.join(self.args.dataset, "cran_queries.json"), 'r'))[:]
        query_ids = [item["query number"] for item in queries_json]
        queries = [item["query"] for item in queries_json]

        processedQueries = self.preprocessQueries(queries, processedDocs=processedDocs)

        self.informationRetriever.build_index(processedDocs, doc_ids)
        doc_IDs_ordered = self.informationRetriever.rank(processedQueries)

        qrels = json.load(open(os.path.join(args.dataset, "cran_qrels.json"), 'r'))[:]

        local_metrics = []
        precisions, recalls, fscores, APs, nDCGs = [], [], [], [], []

        max_k = self.config.get("retrieval", {}).get("k", 30)

        for k in range(1, max_k + 1):

            precision = self.evaluator.meanPrecision(doc_IDs_ordered, query_ids, qrels, k)
            recall = self.evaluator.meanRecall(doc_IDs_ordered, query_ids, qrels, k)
            fscore = self.evaluator.meanFscore(doc_IDs_ordered, query_ids, qrels, k)

            precisions.append(precision)
            recalls.append(recall)
            fscores.append(fscore)

            print(f"Precision, Recall, F-score @ {k}: {precision}, {recall}, {fscore}")

            AP = self.evaluator.averagePrecision(doc_IDs_ordered, query_ids, qrels, k)
            nDCG = self.evaluator.meanNDCG(doc_IDs_ordered, query_ids, qrels, k)

            APs.append(AP)
            nDCGs.append(nDCG)

            print(f"AP, nDCG @ {k}: {AP}, {nDCG}")

            local_metrics.append({
                "k": k,
                "Precision": precision,
                "Recall": recall,
                "F-score": fscore,
                "AP": AP,
                "nDCG": nDCG
            })

        global_MAP = self.evaluator.meanAveragePrecision(doc_IDs_ordered, query_ids, qrels)
        global_MRR = self.evaluator.meanReciprocalRank(doc_IDs_ordered, query_ids, qrels)
        print(f"Global MAP: {global_MAP}")
        print(f"Global MRR: {global_MRR}")

        active_model = self.config.get("retrieval", {}).get("active_model", "vsm")

        # Plot
        k_range = range(1, max_k + 1)
        plt.plot(k_range, precisions, label="Precision")
        plt.plot(k_range, recalls, label="Recall")
        plt.plot(k_range, fscores, label="F-Score")
        plt.plot(k_range, APs, label="AP")
        plt.plot(k_range, nDCGs, label="nDCG")

        plt.legend()
        plt.title("Evaluation Metrics - Cranfield Dataset")
        plt.xlabel("k")
        plt.savefig(os.path.join(self.args.out_folder, f"{active_model}_eval_plot.png"))
        plt.clf()

        # Save metrics to JSON
        json_path = os.path.join(self.args.out_folder, f"{active_model}.json")
        output_data = {
            "global": {
                "MAP": global_MAP,
                "MRR": global_MRR
            },
            "local": local_metrics
        }
        with open(json_path, mode='w') as file:
            json.dump(output_data, file, indent=4)

    def handleCustomQuery(self):

        print("Enter query below")
        query = input()

        processedQuery = self.preprocessQueries([query])[0]

        docs_json = json.load(open(os.path.join(args.dataset, "cran_docs.json"), 'r'))[:]
        doc_ids = [item["id"] for item in docs_json]
        docs = [item["body"] for item in docs_json]

        processedDocs = self.preprocessDocs(docs)

        self.informationRetriever.build_index(processedDocs, doc_ids)
        doc_IDs_ordered = self.informationRetriever.rank([processedQuery])[0]

        print("\nTop five document IDs : ")
        for id_ in doc_IDs_ordered[:5]:
            print(id_)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='main.py')

    parser.add_argument('-dataset', default="cranfield/")
    parser.add_argument('-out_folder', default="output/")
    parser.add_argument('-segmenter', default="punkt")
    parser.add_argument('-tokenizer', default="ptb")
    parser.add_argument('-custom', action="store_true")
    parser.add_argument('-config', default="config.yaml")

    args = parser.parse_args()

    searchEngine = SearchEngine(args)

    if args.custom:
        searchEngine.handleCustomQuery()
    else:
        searchEngine.evaluateDataset()
