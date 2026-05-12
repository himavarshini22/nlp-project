from models.lsa_retriever import LSARetriever
from models.esa_retriever import ESARetriever
from models.gat_retriever import GATRetriever
from models.autoencoder_retriever import AutoencoderRetriever
from informationRetrieval import InformationRetrieval

def get_retriever(config):
    model_name = config.get("model", "vsm")
    
    if model_name == "vsm":
        return InformationRetrieval()
    elif model_name == "lsa":
        components = config.get("components", 100)
        return LSARetriever(components=components)
    elif model_name == "esa":
        return ESARetriever()
    elif model_name == "gat":
        return GATRetriever()
    elif model_name == "autoencoder":
        return AutoencoderRetriever()
        
    raise ValueError("Model not supported")
