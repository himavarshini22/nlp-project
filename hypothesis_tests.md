# Hypothesis Testing — Cranfield IR System

**Project:** NLP Search Engine Evaluation  
**Dataset:** Cranfield (225 queries, 1400 documents)  
**Significance level:** α = 0.05  
**Test type:** Paired t-test (per-k metric observations, k = 1…30)  
**Utility:** `util.py` → `run_paired_ttest(scores_a, scores_b, alpha, tail)`  
**Runner:** `run_hypothesis_tests.py`  
**Outputs:** `output/hypothesis/`

---

## Methodology

Each retriever produces metric values over k = 1 to 30  
(AP@k, nDCG@k, Precision@k, Recall@k). The 30 k-level values form a
**paired** sample (same k values compared across two systems), so a
**paired t-test** is appropriate (n=30, df=29).

The t-statistic is: t = d̄ / (s_d / √n), where d̄ = mean of differences.

The p-value is computed analytically using the regularised incomplete  
beta function (pure Python in `util.py`, no scipy needed).

**Tail selection:**
- **Two-tailed** → H₁ states the systems *differ* (no direction assumed)
- **One-tailed (greater)** → H₁ states system A *outperforms* system B

---

## Retriever Summary (Current Config)

| Retriever           | MAP    | MRR    | Avg Retrieval Time |
|---------------------|--------|--------|--------------------|
| VSM (TF-IDF)        | 0.3659 | 0.7240 | 0.0426 s           |
| LSA                 | 0.3496 | 0.6586 | —                  |
| ESA                 | 0.3951 | 0.7508 | —                  |
| KMeans              | 0.3213 | 0.6737 | —                  |
| Autoencoder         | 0.2195 | 0.5453 | 0.0010 s           |
| Bipartite Graph     | 0.3853 | 0.7724 | 0.0100 s           |
| Sentence Transformer| 0.3316 | 0.6900 | 0.0045 s           |
| Word2Vec            | 0.1209 | 0.3453 | 0.0009 s           |

---

## Hypothesis Tests

---

### H1 — VSM vs LSA (AP@k, two-tailed)

**Motivation:** VSM uses raw TF-IDF; LSA adds SVD dimensionality reduction. Do they produce significantly different AP@k curves?

| Field   | Value |
|---------|-------|
| **H₀** | VSM and LSA have the same mean AP@k (μ_VSM = μ_LSA) |
| **H₁** | VSM and LSA differ in mean AP@k (μ_VSM ≠ μ_LSA) |
| **Metric** | AP@k, k = 1…30 |
| **Tail** | Two-tailed |
| **t-statistic** | 25.361 |
| **p-value** | < 0.0001 |
| **Result** | ✅ **Reject H₀** — VSM significantly outperforms LSA |

---

### H2 — ESA > VSM (AP@k, one-tailed)

**Motivation:** ESA enriches queries with Wikipedia concept weights. We expect ESA to beat the baseline VSM.

| Field   | Value |
|---------|-------|
| **H₀** | ESA AP@k ≤ VSM AP@k |
| **H₁** | ESA AP@k > VSM AP@k |
| **Metric** | AP@k, k = 1…30 |
| **Tail** | One-tailed (greater) |
| **t-statistic** | 17.069 |
| **p-value** | < 0.0001 |
| **Result** | ✅ **Reject H₀** — ESA significantly outperforms VSM |

---

### H3 — SentenceTransformer vs VSM (nDCG@k, two-tailed)

**Motivation:** Sentence Transformer uses dense semantic embeddings. Does it achieve significantly different nDCG compared to sparse VSM?

| Field   | Value |
|---------|-------|
| **H₀** | SentenceTransformer and VSM have the same mean nDCG@k |
| **H₁** | SentenceTransformer and VSM differ in mean nDCG@k |
| **Metric** | nDCG@k, k = 1…30 |
| **Tail** | Two-tailed |
| **t-statistic** | −22.686 |
| **p-value** | < 0.0001 |
| **Result** | ✅ **Reject H₀** — VSM has significantly higher nDCG@k than SentenceTransformer on Cranfield |

---

### H4 — Bipartite Graph > VSM (AP@k, one-tailed)

**Motivation:** Bipartite Graph uses spreading activation for implicit query expansion. We hypothesise this beats the plain TF-IDF baseline.

| Field   | Value |
|---------|-------|
| **H₀** | Bipartite Graph AP@k ≤ VSM AP@k |
| **H₁** | Bipartite Graph AP@k > VSM AP@k |
| **Metric** | AP@k, k = 1…30 |
| **Tail** | One-tailed (greater) |
| **t-statistic** | 28.871 |
| **p-value** | < 0.0001 |
| **Result** | ✅ **Reject H₀** — Bipartite Graph significantly outperforms VSM |

---

### H5 — ESA vs Bipartite Graph (AP@k, two-tailed)

**Motivation:** ESA and Bipartite Graph are the two top performers. Is their difference statistically significant?

| Field   | Value |
|---------|-------|
| **H₀** | ESA and Bipartite Graph have the same mean AP@k |
| **H₁** | ESA and Bipartite Graph differ in mean AP@k |
| **Metric** | AP@k, k = 1…30 |
| **Tail** | Two-tailed |
| **t-statistic** | 4.980 |
| **p-value** | < 0.0001 |
| **Result** | ✅ **Reject H₀** — ESA and Bipartite Graph differ significantly; ESA leads |

---

### H6 — Autoencoder vs Word2Vec (AP@k, two-tailed)

**Motivation:** Both are neural/embedding approaches trained on corpus data. Do they achieve statistically different AP@k?

| Field   | Value |
|---------|-------|
| **H₀** | Autoencoder and Word2Vec have the same mean AP@k |
| **H₁** | Autoencoder and Word2Vec differ in mean AP@k |
| **Metric** | AP@k, k = 1…30 |
| **Tail** | Two-tailed |
| **t-statistic** | 37.883 |
| **p-value** | < 0.0001 |
| **Result** | ✅ **Reject H₀** — Autoencoder significantly outperforms Word2Vec |

---

### H7 — KMeans vs LSA (nDCG@k, two-tailed)

**Motivation:** KMeans clusters documents in LSA space and retrieves by cluster proximity. Is it significantly better/worse than LSA directly?

| Field   | Value |
|---------|-------|
| **H₀** | KMeans and LSA have the same mean nDCG@k |
| **H₁** | KMeans and LSA differ in mean nDCG@k |
| **Metric** | nDCG@k, k = 1…30 |
| **Tail** | Two-tailed |
| **t-statistic** | −3.359 |
| **p-value** | 0.0022 |
| **Result** | ✅ **Reject H₀** — LSA has significantly higher nDCG@k than KMeans |

---

### H8 — VSM > Word2Vec (AP@k, one-tailed)

**Motivation:** Word2Vec trained on small Cranfield corpus may underperform the simple TF-IDF baseline.

| Field   | Value |
|---------|-------|
| **H₀** | VSM AP@k ≤ Word2Vec AP@k |
| **H₁** | VSM AP@k > Word2Vec AP@k |
| **Metric** | AP@k, k = 1…30 |
| **Tail** | One-tailed (greater) |
| **t-statistic** | 28.749 |
| **p-value** | < 0.0001 |
| **Result** | ✅ **Reject H₀** — VSM significantly outperforms Word2Vec |

---

### H9 — ESA vs LSA (Precision@k, two-tailed)

**Motivation:** ESA enriches term representation; LSA compresses it. Is the precision difference significant across all k?

| Field   | Value |
|---------|-------|
| **H₀** | ESA and LSA have the same mean Precision@k |
| **H₁** | ESA and LSA differ in mean Precision@k |
| **Metric** | Precision@k, k = 1…30 |
| **Tail** | Two-tailed |
| **t-statistic** | 5.142 |
| **p-value** | < 0.0001 |
| **Result** | ✅ **Reject H₀** — ESA has significantly higher Precision@k |

---

### H10 — SentenceTransformer > KMeans (Recall@k, one-tailed)

**Motivation:** Dense embeddings should capture more relevant documents at high k. Does ST have better recall than KMeans?

| Field   | Value |
|---------|-------|
| **H₀** | SentenceTransformer Recall@k ≤ KMeans Recall@k |
| **H₁** | SentenceTransformer Recall@k > KMeans Recall@k |
| **Metric** | Recall@k, k = 1…30 |
| **Tail** | One-tailed (greater) |
| **t-statistic** | 1.651 |
| **p-value** | 0.0548 |
| **Result** | ❌ **Fail to reject H₀** — Difference not significant at α = 0.05 (marginal; p ≈ 0.055) |

---

### H11 — ESA vs SentenceTransformer (AP@k, two-tailed)

**Motivation:** Top classical (ESA) vs top neural (ST) retriever. Is there a statistically significant AP gap?

| Field   | Value |
|---------|-------|
| **H₀** | ESA and SentenceTransformer have the same mean AP@k |
| **H₁** | ESA and SentenceTransformer differ in mean AP@k |
| **Metric** | AP@k, k = 1…30 |
| **Tail** | Two-tailed |
| **t-statistic** | 20.565 |
| **p-value** | < 0.0001 |
| **Result** | ✅ **Reject H₀** — ESA significantly outperforms SentenceTransformer on Cranfield |

---

### H12 — Bipartite Graph > LSA (nDCG@k, one-tailed)

**Motivation:** Bipartite Graph uses graph-based query expansion which should surface relevant documents at higher ranks than LSA.

| Field   | Value |
|---------|-------|
| **H₀** | Bipartite Graph nDCG@k ≤ LSA nDCG@k |
| **H₁** | Bipartite Graph nDCG@k > LSA nDCG@k |
| **Metric** | nDCG@k, k = 1…30 |
| **Tail** | One-tailed (greater) |
| **t-statistic** | 35.340 |
| **p-value** | < 0.0001 |
| **Result** | ✅ **Reject H₀** — Bipartite Graph significantly outperforms LSA in nDCG@k |

---

### H13 — Autoencoder vs KMeans (AP@k, two-tailed)

**Motivation:** Both reduce documents to a latent space. Do they achieve significantly different AP@k? Which latent-space method is better?

| Field   | Value |
|---------|-------|
| **H₀** | Autoencoder and KMeans have the same mean AP@k |
| **H₁** | Autoencoder and KMeans differ in mean AP@k |
| **Metric** | AP@k, k = 1…30 |
| **Tail** | Two-tailed |
| **t-statistic** | −26.112 |
| **p-value** | < 0.0001 |
| **Result** | ✅ **Reject H₀** — KMeans significantly outperforms Autoencoder in AP@k |

---

### H14 — VSM: Clean vs Noisy Queries (AP@k, one-tailed)

**Motivation:** Noisy queries (typos from `generate_noisy_queries.py`) should degrade retrieval. Does VSM suffer significantly under noise?

| Field   | Value |
|---------|-------|
| **H₀** | VSM AP@k (clean queries) ≤ VSM AP@k (noisy queries) |
| **H₁** | VSM AP@k (clean) > VSM AP@k (noisy) |
| **Metric** | AP@k, k = 1…30 |
| **Tail** | One-tailed (greater) |
| **Expected result** | Reject H₀ — typos corrupt TF-IDF term matching |
| **Status** | ⏳ Pending — generate `output/vsm_noisy.json` (see instructions below) |

---

### H15 — SentenceTransformer: Clean vs Noisy Queries (AP@k, one-tailed)

**Motivation:** Dense embedding models may be more robust to typos than sparse keyword methods. Compare ST on clean vs noisy queries.

| Field   | Value |
|---------|-------|
| **H₀** | SentenceTransformer AP@k (clean) ≤ AP@k (noisy) |
| **H₁** | SentenceTransformer AP@k (clean) > AP@k (noisy) |
| **Metric** | AP@k, k = 1…30 |
| **Tail** | One-tailed (greater) |
| **Expected result** | Reject H₀, but smaller t than VSM — ST more robust to noise |
| **Status** | ⏳ Pending — generate `output/sentence_transformer_noisy.json` |

---

## Summary Table

| ID | System A | System B | Metric | t | p-value | Significant? |
|----|----------|----------|--------|---|---------|-------------|
| H1 | VSM | LSA | AP@k | 25.361 | <0.0001 | ✅ Yes |
| H2 | ESA | VSM | AP@k | 17.069 | <0.0001 | ✅ Yes |
| H3 | SentenceTransformer | VSM | nDCG@k | −22.686 | <0.0001 | ✅ Yes |
| H4 | BipartiteGraph | VSM | AP@k | 28.871 | <0.0001 | ✅ Yes |
| H5 | ESA | BipartiteGraph | AP@k | 4.980 | <0.0001 | ✅ Yes |
| H6 | Autoencoder | Word2Vec | AP@k | 37.883 | <0.0001 | ✅ Yes |
| H7 | KMeans | LSA | nDCG@k | −3.359 | 0.0022 | ✅ Yes |
| H8 | VSM | Word2Vec | AP@k | 28.749 | <0.0001 | ✅ Yes |
| H9 | ESA | LSA | Precision@k | 5.142 | <0.0001 | ✅ Yes |
| H10 | SentenceTransformer | KMeans | Recall@k | 1.651 | 0.0548 | ❌ No |
| H11 | ESA | SentenceTransformer | AP@k | 20.565 | <0.0001 | ✅ Yes |
| H12 | BipartiteGraph | LSA | nDCG@k | 35.340 | <0.0001 | ✅ Yes |
| H13 | Autoencoder | KMeans | AP@k | −26.112 | <0.0001 | ✅ Yes |
| H14 | VSM_clean | VSM_noisy | AP@k | — | — | ⏳ Pending |
| H15 | ST_clean | ST_noisy | AP@k | — | — | ⏳ Pending |

**12 / 13 completed tests are significant at α = 0.05.**

---

## Running Noisy-Query Tests (H14 & H15)

```bash
# Step 1: Edit main.py line 151 to use noisy queries:
#   queries_json = json.load(open(os.path.join(self.args.dataset, "cran_queries_noisy.json")))

# Step 2: Run VSM with noisy queries
# Set active_model: vsm in config.yaml, then:
./env/bin/python main.py
cp output/vsm.json output/vsm_noisy.json

# Step 3: Run Sentence Transformer with noisy queries
# Set active_model: sentence_transformer in config.yaml, then:
./env/bin/python main.py
cp output/sentence_transformer.json output/sentence_transformer_noisy.json

# Step 4: Re-run hypothesis tests
./env/bin/python run_hypothesis_tests.py
```

---

## Generated Plots (`output/hypothesis/`)

| File | Description |
|------|-------------|
| `p_value_gaussian.png` | Standard normal curve per test; shaded rejection region at α=0.05; dashed line = observed t |
| `map_bar_chart.png` | MAP bar chart across all 8 retrievers |
| `results_table.png` | Colour-coded HTML-style table (red = significant, green = not significant) |
| `ap_curves.png` | AP@k curves for all retrievers on one axes |
| `results_table.csv` | Machine-readable results with all statistics |
