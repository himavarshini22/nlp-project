from retrievers.lsa_retriever import LSARetriever
from retrievers.esa_retriever import ESARetriever
from retrievers.gat_retriever import GATRetriever
from retrievers.autoencoder_retriever import AutoencoderRetriever
from retrievers.tfidf_retriever import TFIDFRetriever
from retrievers.kmeans_retriever import KMeansRetriever

def get_retriever(config):
    active_model = config.get("active_model", "vsm")
    model_config = config.get(active_model, {})
    
    if active_model == "vsm":
        return TFIDFRetriever()
    elif active_model == "lsa":
        return LSARetriever(model_config)
    elif active_model == "esa":
        return ESARetriever(model_config)
    elif active_model == "gat":
        return GATRetriever(model_config)
    elif active_model == "autoencoder":
        return AutoencoderRetriever(model_config)
    elif active_model == "kmeans":
        return KMeansRetriever(model_config)
        
    raise ValueError("Model not supported")
