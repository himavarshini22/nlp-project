import pandas as pd
import matplotlib.pyplot as plt
import os

def plot_times():

    try:

        vsm_df = pd.read_csv(
            "results/vsm_query_times.csv"
        )

        kmeans_df = pd.read_csv(
            "results/kmeans_query_times.csv"
        )

    except FileNotFoundError as e:

        print(f"error: {e}")

        return

    queries = vsm_df["Query_ID"]

    vsm_times = vsm_df["Retrieval_Time_Seconds"]

    kmeans_times = kmeans_df["Retrieval_Time_Seconds"]

    if not os.path.exists("figures"):

        os.makedirs("figures")

    plt.figure(figsize=(12, 6))

    plt.plot(
        queries,
        vsm_times,
        label="Without Clustering",
        linewidth=1.5
    )

    plt.plot(
        queries,
        kmeans_times,
        label="With Clustering",
        linewidth=1.5
    )

    plt.title(
        "Retrieval Time Comparison"
    )

    plt.xlabel(
        "Query Number"
    )

    plt.ylabel(
        "Time (seconds)"
    )

    plt.legend()

    plt.grid(True)

    save_path = os.path.join(
        "results",
        "retrieval_time_comparison.png"
    )

    plt.savefig(
        save_path,
        bbox_inches='tight'
    )

    print(f"plot saved to: {save_path}")

    plt.show()

if __name__ == "__main__":

    plot_times()