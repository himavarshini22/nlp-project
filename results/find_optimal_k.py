import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import silhouette_score

def find_optimal_k():

    print("loading tf-idf matrix")

    try:
        df = pd.read_csv("results/tfidf_matrix.csv", index_col=0)

    except FileNotFoundError:
        print("error: tfidf_matrix.csv not found.")
        return

    X = df.values

    print(f"original matrix shape: {x.shape}")

    X_normalized = normalize(
        X,
        norm='l2',
        axis=1
    )

    print("l2 normalization completed.")

    max_k = min(
        20,
        X.shape[0] - 1
    )

    k_values = range(2, max_k + 1)

    inertia_values = []

    silhouette_scores = []

    print("\nrunning k-means\n")

    for k in k_values:

        kmeans = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        labels = kmeans.fit_predict(
            X
        )

        inertia = kmeans.inertia_

        silhouette = silhouette_score(
            X,
            labels
        )

        inertia_values.append(inertia)

        silhouette_scores.append(
            silhouette
        )

        print(
            f"k={k:2d} | "
            f"Inertia={inertia:.2f} | "
            f"Silhouette={silhouette:.4f}"
        )

    if not os.path.exists("figures"):
        os.makedirs("figures")

    plt.figure(figsize=(10, 6))

    plt.plot(
        k_values,
        inertia_values,
        marker='o'
    )

    plt.title(
        "Elbow Method using SVD + L2 Normalization"
    )

    plt.xlabel("Number of Clusters (k)")

    plt.ylabel("Inertia (Distortion)")

    plt.xticks(list(k_values))

    plt.grid(True)

    elbow_plot_path = os.path.join(
        "results",
        "elbow_plot_svd.png"
    )

    plt.savefig(elbow_plot_path)

    print(
        f"\nElbow plot saved to: "
        f"{elbow_plot_path}"
    )

    plt.show()

    plt.figure(figsize=(10, 6))

    plt.plot(
        k_values,
        silhouette_scores,
        marker='o'
    )

    plt.title(
        "Silhouette Score using "
        "SVD + L2 Normalization"
    )

    plt.xlabel("Number of Clusters (k)")

    plt.ylabel("Silhouette Score")

    plt.xticks(list(k_values))

    plt.grid(True)

    silhouette_plot_path = os.path.join(
        "results",
        "silhouette_plot_svd.png"
    )

    plt.savefig(silhouette_plot_path)

    print(
        f"Silhouette plot saved to: "
        f"{silhouette_plot_path}"
    )

    plt.show()

    best_k = k_values[
        np.argmax(silhouette_scores)
    ]

    best_score = max(
        silhouette_scores
    )

    print("\n--------------------------------------")

    print(
        f"Best k according to "
        f"Silhouette Score: {best_k}"
    )

    print(
        f"Best Silhouette Score: "
        f"{best_score:.4f}"
    )

    print("--------------------------------------")

if __name__ == "__main__":

    find_optimal_k()