import yaml, os

models = ['bipartite_graph', 'autoencoder', 'word2vec', 'sentence_transformer']
with open('config.yaml', 'r') as f:
    config = yaml.safe_load(f)

for m in models:
    config['retrieval']['active_model'] = m
    with open('config.yaml', 'w') as f:
        yaml.dump(config, f)
    print(f"Running {m}")
    os.system("./env/bin/python main.py")
