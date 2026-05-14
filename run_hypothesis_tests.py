import os, json, math, csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from util import paired_ttest

OUT_DIR = "output/hypothesis"
os.makedirs(OUT_DIR, exist_ok=True)


def load_metric(name, key):
    path = f"output/{name}.json"
    if not os.path.exists(path):
        return None
    data = json.load(open(path))
    return [entry[key] for entry in data["local"]]


def global_map(name):
    path = f"output/{name}.json"
    if not os.path.exists(path):
        return None
    return json.load(open(path))["global"]["MAP"]


def run_tests():
    tests = []

    pairs = [
        ("H1",  "VSM", "vsm", "AP",  "LSA", "lsa", "AP",  "two",     "VSM and LSA have equal AP@k", "VSM and LSA differ in AP@k"),
        ("H2",  "ESA", "esa", "AP",  "VSM", "vsm", "AP",  "greater", "ESA AP@k <= VSM AP@k",         "ESA AP@k > VSM AP@k"),
        ("H3",  "SentTrans", "sentence_transformer", "nDCG", "VSM", "vsm", "nDCG", "two", "ST and VSM have equal nDCG@k", "ST and VSM differ in nDCG@k"),
        ("H4",  "BipartiteGraph", "bipartite_graph", "AP", "VSM", "vsm", "AP", "greater", "BG AP@k <= VSM AP@k", "BG AP@k > VSM AP@k"),
        ("H5",  "ESA", "esa", "AP",  "BipartiteGraph", "bipartite_graph", "AP", "two", "ESA and BG have equal AP@k", "ESA and BG differ in AP@k"),
        ("H6",  "Autoencoder", "autoencoder", "AP", "Word2Vec", "word2vec", "AP", "two", "AE and W2V have equal AP@k", "AE and W2V differ in AP@k"),
        ("H7",  "KMeans", "kmeans", "nDCG", "LSA", "lsa", "nDCG", "two", "KMeans and LSA have equal nDCG@k", "KMeans and LSA differ in nDCG@k"),
        ("H8",  "VSM", "vsm", "AP",  "Word2Vec", "word2vec", "AP", "greater", "VSM AP@k <= Word2Vec AP@k", "VSM AP@k > Word2Vec AP@k"),
        ("H9",  "ESA", "esa", "Precision", "LSA", "lsa", "Precision", "two", "ESA and LSA have equal Precision@k", "ESA and LSA differ in Precision@k"),
        ("H10", "SentTrans", "sentence_transformer", "Recall", "KMeans", "kmeans", "Recall", "greater", "ST Recall@k <= KMeans Recall@k", "ST Recall@k > KMeans Recall@k"),
        ("H11", "ESA", "esa", "AP",  "SentTrans", "sentence_transformer", "AP", "two", "ESA and ST have equal AP@k", "ESA and ST differ in AP@k"),
        ("H12", "BipartiteGraph", "bipartite_graph", "nDCG", "LSA", "lsa", "nDCG", "greater", "BG nDCG@k <= LSA nDCG@k", "BG nDCG@k > LSA nDCG@k"),
        ("H13", "Autoencoder", "autoencoder", "AP", "KMeans", "kmeans", "AP", "two", "AE and KMeans have equal AP@k", "AE and KMeans differ in AP@k"),
    ]

    key_map = {"AP": "AP", "nDCG": "nDCG", "Precision": "Precision", "Recall": "Recall"}

    for row in pairs:
        hid, nameA, fileA, metA, nameB, fileB, metB, tail, h0, h1 = row
        a = load_metric(fileA, key_map[metA])
        b = load_metric(fileB, key_map[metB])
        if a is None or b is None:
            continue
        res = paired_ttest(a, b, tail=tail)
        tests.append({
            "id": hid, "H0": h0, "H1": h1,
            "system_A": nameA, "system_B": nameB,
            "metric": metA + "@k",
            **res
        })

    return tests


def plot_gaussians(tests):
    n = len(tests)
    cols = 3
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols*5, rows*3.2))
    axes = axes.flatten()

    x = np.linspace(-5, 5, 500)
    y = np.exp(-0.5 * x**2) / math.sqrt(2 * math.pi)

    for i, t in enumerate(tests):
        ax = axes[i]
        t_obs = min(max(t["t"], -5), 5)
        sig = t["significant"]

        ax.plot(x, y, color="#2c3e50", lw=1.8)

        if t["tail"] == "two":
            ax.fill_between(x, y, where=(x <= -1.96), color="#e74c3c", alpha=0.3)
            ax.fill_between(x, y, where=(x >= 1.96),  color="#e74c3c", alpha=0.3)
        else:
            ax.fill_between(x, y, where=(x >= 1.645), color="#e74c3c", alpha=0.3)

        color = "#e74c3c" if sig else "#27ae60"
        ax.axvline(t_obs, color=color, lw=2.0, linestyle="--",
                   label=f"t={t['t']:.2f}")

        ax.set_title(f"{t['id']}: {t['system_A']} vs {t['system_B']}\n"
                     f"p={t['p_value']:.4f} {'sig' if sig else 'ns'}",
                     fontsize=8, fontweight="bold")
        ax.set_xlabel("t", fontsize=7)
        ax.tick_params(labelsize=6)
        ax.legend(fontsize=6)

    for j in range(len(tests), len(axes)):
        axes[j].set_visible(False)

    plt.suptitle("Paired t-test: p-value on Gaussian curve (shaded = rejection region, alpha=0.05)",
                 fontsize=10, y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "p_value_gaussian.png"), dpi=150, bbox_inches="tight")
    plt.close()


def plot_map_bar():
    names  = ["vsm", "lsa", "esa", "kmeans", "autoencoder", "bipartite_graph", "sentence_transformer", "word2vec"]
    labels = ["VSM", "LSA", "ESA", "KMeans", "Autoencoder", "BGraph", "SentTrans", "Word2Vec"]
    maps = []
    valid_labels = []
    for n, l in zip(names, labels):
        m = global_map(n)
        if m is not None:
            maps.append(m)
            valid_labels.append(l)

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = plt.cm.viridis([i/len(maps) for i in range(len(maps))])
    bars = ax.bar(valid_labels, maps, color=colors, edgecolor="white")

    for bar, val in zip(bars, maps):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{val:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_ylim(0, max(maps) * 1.18)
    ax.set_ylabel("MAP")
    ax.set_title("MAP across all retrievers (Cranfield)")
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "map_bar_chart.png"), dpi=150)
    plt.close()


def plot_ap_curves():
    names  = ["vsm", "lsa", "esa", "kmeans", "autoencoder", "bipartite_graph", "sentence_transformer", "word2vec"]
    labels = ["VSM", "LSA", "ESA", "KMeans", "Autoencoder", "BGraph", "SentTrans", "Word2Vec"]
    fig, ax = plt.subplots(figsize=(11, 6))
    colors = plt.cm.tab10(np.linspace(0, 1, len(names)))

    for name, label, color in zip(names, labels, colors):
        curve = load_metric(name, "AP")
        if curve:
            ax.plot(range(1, 31), curve, label=label, color=color, lw=1.8, marker="o", markersize=3)

    ax.set_xlabel("k")
    ax.set_ylabel("AP@k")
    ax.set_title("AP@k curves — all retrievers")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "ap_curves.png"), dpi=150)
    plt.close()


def plot_table(tests):
    headers = ["ID", "System A", "System B", "Metric", "t", "p-value", "Sig?"]
    rows = [[t["id"], t["system_A"], t["system_B"], t["metric"],
             f"{t['t']:.3f}", f"{t['p_value']:.4f}",
             "Yes" if t["significant"] else "No"] for t in tests]

    fig, ax = plt.subplots(figsize=(14, 0.5 * len(rows) + 2))
    ax.axis("off")
    tbl = ax.table(cellText=rows, colLabels=headers, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1, 1.6)

    for col in range(len(headers)):
        tbl[(0, col)].set_facecolor("#2c3e50")
        tbl[(0, col)].set_text_props(color="white", fontweight="bold")
    for i, t in enumerate(tests, 1):
        c = "#fde8e8" if t["significant"] else "#e8f8e8"
        for col in range(len(headers)):
            tbl[(i, col)].set_facecolor(c)

    ax.set_title("Hypothesis Test Results (alpha = 0.05)", fontsize=13, fontweight="bold", pad=20)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "results_table.png"), dpi=150, bbox_inches="tight")
    plt.close()


def save_csv(tests):
    fields = ["id", "H0", "H1", "system_A", "system_B", "metric", "n",
              "mean_a", "mean_b", "mean_diff", "t", "df", "p_value", "significant", "tail"]
    with open(os.path.join(OUT_DIR, "results_table.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(tests)


if __name__ == "__main__":
    tests = run_tests()

    print(f"\n{'ID':<5} {'A vs B':<30} {'Metric':<12} {'t':>7} {'p':>8} {'Sig?':>6}")
    print("-" * 70)
    for t in tests:
        pair = f"{t['system_A']} vs {t['system_B']}"
        sig = "YES" if t["significant"] else "no"
        print(f"{t['id']:<5} {pair:<30} {t['metric']:<12} {t['t']:>7.3f} {t['p_value']:>8.4f} {sig:>6}")
    print(f"\nSignificant: {sum(t['significant'] for t in tests)} / {len(tests)}\n")

    plot_gaussians(tests)
    plot_map_bar()
    plot_ap_curves()
    plot_table(tests)
    save_csv(tests)

    print("Outputs saved to", OUT_DIR)
