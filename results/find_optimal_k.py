import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import silhouette_score


def find_optimal_k():

    print("Loading TF-IDF matrix...")

    try:
        # rows -> documents
        # cols -> terms
        df = pd.read_csv("results/tfidf_matrix.csv", index_col=0)

    except FileNotFoundError:
        print("Error: tfidf_matrix.csv not found.")
        return

    # ---------------------------------------------------------
    # Convert dataframe to numpy array
    # ---------------------------------------------------------

    X = df.values

    print(f"Original matrix shape: {X.shape}")

    # ---------------------------------------------------------
    # L2 NORMALIZATION
    # ---------------------------------------------------------

    X_normalized = normalize(
        X,
        norm='l2',
        axis=1
    )

    print("L2 normalization completed.")

    # ---------------------------------------------------------
    # SVD / LSA DIMENSIONALITY REDUCTION
    # ---------------------------------------------------------

    # n_components = min(
    #     100,
    #     X_normalized.shape[1] - 1
    # )

    # svd = TruncatedSVD(
    #     n_components=n_components,
    #     random_state=42
    # )

    # X_reduced = svd.fit_transform(
    #     X_normalized
    # )

    # print("SVD completed.")

    # print(f"Reduced matrix shape: {X_reduced.shape}")

    # explained_variance = (
    #     svd.explained_variance_ratio_.sum()
    # )

    # print(
    #     f"Total explained variance: "
    #     f"{explained_variance:.4f}"
    # )

    # ---------------------------------------------------------
    # K RANGE
    # ---------------------------------------------------------

    max_k = min(
        20,
        X.shape[0] - 1
    )

    k_values = range(2, max_k + 1)

    inertia_values = []

    silhouette_scores = []

    print("\nRunning K-Means...\n")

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

    # ---------------------------------------------------------
    # CREATE FIGURES DIRECTORY
    # ---------------------------------------------------------

    if not os.path.exists("figures"):
        os.makedirs("figures")

    # ---------------------------------------------------------
    # ELBOW PLOT
    # ---------------------------------------------------------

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

    # ---------------------------------------------------------
    # SILHOUETTE SCORE PLOT
    # ---------------------------------------------------------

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

    # ---------------------------------------------------------
    # BEST K
    # ---------------------------------------------------------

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