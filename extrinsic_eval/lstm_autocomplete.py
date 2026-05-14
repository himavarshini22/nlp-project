"""
LSTM Query Autocomplete
=======================
Usage
-----
# First run  → trains from scratch, saves model, then runs inference
python lstm_autocomplete.py --top_k 5 --n_words 4

# Subsequent runs → skips training, loads saved model, runs inference only
python lstm_autocomplete.py --top_k 3 --n_words 3

# Force retrain even if a saved model exists
python lstm_autocomplete.py --retrain --top_k 5 --n_words 4

Inference input  : CFG["trimmed_path"]  (cran_queries_trimmed.json)
                   Same format as cran_queries.json — each item has a "query" key.
                   Partial / trimmed queries are treated as prefixes.

Inference output : top_k next-word suggestions  +  3 beam-search full completions
"""

import argparse
import json
import os
import pickle
import random
import re
from collections import Counter

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset


# ════════════════════════════════════════════════════════════
# 0.  CLI ARGUMENTS
# ════════════════════════════════════════════════════════════

parser = argparse.ArgumentParser(description="LSTM Query Autocomplete")
parser.add_argument("--top_k",   type=int,   default=3,
                    help="Next-word candidates to show (default: 3)")
parser.add_argument("--n_words", type=int,   default=3,
                    help="Words to generate via beam search (default: 3)")
parser.add_argument("--retrain", action="store_true",
                    help="Force retrain even if saved model exists")
args = parser.parse_args()


# ════════════════════════════════════════════════════════════
# 1.  CONFIG
# ════════════════════════════════════════════════════════════

CFG = {
    # ── paths ─────────────────────────────────────────────
    "clean_path"   : "cranfield/cran_queries.json",
    "noisy_path"   : "cranfield/cran_queries_noisy.json",
    "trimmed_path" : "cranfield/cran_queries_trimmed.json",   # inference input
    "save_dir"     : "models/autocomplete_model",

    # ── data ──────────────────────────────────────────────
    "max_len"        : 6,     # context window (tokens)
    "min_freq"       : 1,     # min word freq to include in vocab
    "noisy_fraction" : 0.5,   # fraction of noisy queries to mix in

    # ── model ─────────────────────────────────────────────
    "embed_dim"  : 64,
    "hidden_dim" : 128,
    "num_layers" : 2,
    "dropout"    : 0.3,

    # ── training ──────────────────────────────────────────
    "batch_size" : 32,
    "lr"         : 0.001,
    "epochs"     : 50,
    "val_split"  : 0.1,
    "patience"   : 6,
}

# All saved artifacts live under save_dir
_sd = CFG["save_dir"]
PATHS = {
    "model"  : f"{_sd}/best_model.pt",
    "w2i"    : f"{_sd}/word2idx.pkl",
    "i2w"    : f"{_sd}/idx2word.pkl",
    "config" : f"{_sd}/model_config.json",
    "plot"   : f"{_sd}/loss_curve.png",
}

os.makedirs(_sd, exist_ok=True)


# ════════════════════════════════════════════════════════════
# 2.  HELPERS
# ════════════════════════════════════════════════════════════

def load_queries(path: str) -> list[str]:
    with open(path, "r") as f:
        data = json.load(f)
    return [item["query"] for item in data]


def tokenize(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return text.split()


def model_exists() -> bool:
    """Return True only when ALL required artifacts are on disk."""
    required = [PATHS["model"], PATHS["w2i"], PATHS["i2w"], PATHS["config"]]
    return all(os.path.exists(p) for p in required)


# ════════════════════════════════════════════════════════════
# 3.  DATASET
# ════════════════════════════════════════════════════════════

class QueryDataset(Dataset):
    """Left-pads to max_len so the most recent token is always last."""

    def __init__(self, X: list, Y: list, word2idx: dict, max_len: int):
        self.X        = X
        self.Y        = Y
        self.word2idx = word2idx
        self.max_len  = max_len

    def __len__(self):
        return len(self.X)

    def _encode(self, tokens: list[str]) -> list[int]:
        ids = [self.word2idx.get(w, self.word2idx["<UNK>"]) for w in tokens]
        if len(ids) < self.max_len:
            ids = [0] * (self.max_len - len(ids)) + ids
        else:
            ids = ids[-self.max_len:]
        return ids

    def __getitem__(self, idx):
        seq    = torch.tensor(self._encode(self.X[idx]), dtype=torch.long)
        target = torch.tensor(
            self.word2idx.get(self.Y[idx], self.word2idx["<UNK>"]),
            dtype=torch.long,
        )
        return seq, target


def make_loader(X, Y, word2idx, max_len, batch_size, shuffle=True):
    ds = QueryDataset(X, Y, word2idx, max_len)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


# ════════════════════════════════════════════════════════════
# 4.  MODEL
# ════════════════════════════════════════════════════════════

class LSTMAutocomplete(nn.Module):

    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers, dropout, **_):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embed_dim, hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc      = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x):
        x      = self.embedding(x)            # (B, L, E)
        out, _ = self.lstm(x)                 # (B, L, H)
        out    = self.dropout(out[:, -1, :])  # last timestep only
        return self.fc(out)                   # (B, V)


# ════════════════════════════════════════════════════════════
# 5.  TRAINING
# ════════════════════════════════════════════════════════════

def train():
    print("\n" + "═"*60)
    print("  TRAINING MODE")
    print("═"*60)

    # ── 5a. load & mix data ──────────────────────────────────
    clean_queries = load_queries(CFG["clean_path"])
    noisy_queries = load_queries(CFG["noisy_path"])
    num_noisy     = int(len(noisy_queries) * CFG["noisy_fraction"])
    subset_noisy  = random.sample(noisy_queries, num_noisy)
    all_queries   = clean_queries + subset_noisy
    print(f"Data     : {len(clean_queries)} clean + {len(subset_noisy)} noisy "
          f"= {len(all_queries)} total queries")

    # ── 5b. tokenise ─────────────────────────────────────────
    tokenized       = [tokenize(q) for q in all_queries]
    clean_tokenized = [tokenize(q) for q in clean_queries]

    # ── 5c. vocabulary  (clean only — typos must NOT be targets) ──
    word_counts = Counter(w for q in clean_tokenized for w in q)
    kept_words  = sorted(w for w, c in word_counts.items() if c >= CFG["min_freq"])
    vocab       = ["<PAD>", "<UNK>"] + kept_words
    word2idx    = {w: i for i, w in enumerate(vocab)}
    idx2word    = {i: w for w, i in word2idx.items()}
    vocab_size  = len(vocab)
    print(f"Vocab    : {vocab_size} tokens")

    # ── 5d. (X, Y) pairs ─────────────────────────────────────
    X, Y = [], []
    for query_tokens in tokenized:
        for i in range(1, len(query_tokens)):
            X.append(query_tokens[:i])
            Y.append(query_tokens[i])
    print(f"Samples  : {len(X)} pairs before split")

    X_train, X_val, Y_train, Y_val = train_test_split(
        X, Y, test_size=CFG["val_split"], random_state=42
    )
    print(f"Split    : {len(X_train)} train / {len(X_val)} val\n")

    train_loader = make_loader(X_train, Y_train, word2idx,
                               CFG["max_len"], CFG["batch_size"], shuffle=True)
    val_loader   = make_loader(X_val,   Y_val,   word2idx,
                               CFG["max_len"], CFG["batch_size"], shuffle=False)

    # ── 5e. model, loss, optimiser ───────────────────────────
    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device   : {device}")

    model     = LSTMAutocomplete(
                    vocab_size, CFG["embed_dim"], CFG["hidden_dim"],
                    CFG["num_layers"], CFG["dropout"]
                ).to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=0)   # ignore <PAD>
    optimizer = torch.optim.Adam(model.parameters(), lr=CFG["lr"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer, mode="min", patience=2, factor=0.5
                )

    # ── 5f. epoch runner ─────────────────────────────────────
    def run_epoch(loader, training: bool):
        model.train() if training else model.eval()
        total_loss, total_correct, total = 0.0, 0, 0
        ctx = torch.enable_grad() if training else torch.no_grad()
        with ctx:
            for seqs, targets in loader:
                seqs, targets = seqs.to(device), targets.to(device)
                if training:
                    optimizer.zero_grad()
                logits = model(seqs)
                loss   = criterion(logits, targets)
                if training:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                total_correct += (logits.argmax(-1) == targets).sum().item()
                total_loss    += loss.item() * seqs.size(0)
                total         += seqs.size(0)
        return total_loss / total, total_correct / total

    # ── 5g. training loop with early stopping ────────────────
    best_val_loss  = float("inf")
    patience_count = 0
    early_stop_at  = None
    train_losses, val_losses = [], []

    for epoch in range(1, CFG["epochs"] + 1):
        tl, ta = run_epoch(train_loader, training=True)
        vl, va = run_epoch(val_loader,   training=False)
        scheduler.step(vl)
        train_losses.append(tl)
        val_losses.append(vl)

        print(f"Epoch {epoch:02d}/{CFG['epochs']}  "
              f"train loss={tl:.4f} acc={ta:.3f}  "
              f"val loss={vl:.4f} acc={va:.3f}")

        if vl < best_val_loss:
            best_val_loss  = vl
            patience_count = 0
            torch.save(model.state_dict(), PATHS["model"])
            print("  ✓ checkpoint saved")
        else:
            patience_count += 1
            if patience_count >= CFG["patience"]:
                early_stop_at = epoch
                print(f"  ✗ early stopping at epoch {epoch}")
                break

    # ── 5h. loss curve ───────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5))
    ep_range = range(1, len(train_losses) + 1)
    ax.plot(ep_range, train_losses, label="Train Loss")
    ax.plot(ep_range, val_losses,   label="Val Loss")
    if early_stop_at:
        ax.axvline(early_stop_at, linestyle="--", color="red",
                   label=f"Early stop @ {early_stop_at}")
    ax.set(xlabel="Epoch", ylabel="Loss", title="Training vs Validation Loss")
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    plt.savefig(PATHS["plot"])
    plt.show()
    print(f"  Loss curve → {PATHS['plot']}")

    # ── 5i. save vocab + model config ────────────────────────
    with open(PATHS["w2i"], "wb") as f:
        pickle.dump(word2idx, f)
    with open(PATHS["i2w"], "wb") as f:
        pickle.dump(idx2word, f)
    with open(PATHS["config"], "w") as f:
        json.dump({
            "vocab_size" : vocab_size,
            "embed_dim"  : CFG["embed_dim"],
            "hidden_dim" : CFG["hidden_dim"],
            "num_layers" : CFG["num_layers"],
            "dropout"    : CFG["dropout"],
            "max_len"    : CFG["max_len"],
        }, f, indent=2)

    print(f"\nAll artifacts saved → {_sd}\n")


# ════════════════════════════════════════════════════════════
# 6.  LOAD SAVED MODEL
# ════════════════════════════════════════════════════════════

def load_saved_model():
    """Reconstruct model and vocab entirely from disk."""
    with open(PATHS["config"]) as f:
        cfg = json.load(f)
    with open(PATHS["w2i"],  "rb") as f:
        word2idx = pickle.load(f)
    with open(PATHS["i2w"],  "rb") as f:
        idx2word = pickle.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = LSTMAutocomplete(**cfg).to(device)
    model.load_state_dict(torch.load(PATHS["model"], map_location=device))
    model.eval()

    return model, word2idx, idx2word, cfg["max_len"]


# ════════════════════════════════════════════════════════════
# 7.  INFERENCE HELPERS
# ════════════════════════════════════════════════════════════

def _encode_prefix(tokens: list[str], word2idx: dict, max_len: int) -> list[int]:
    ids = [word2idx.get(w, word2idx["<UNK>"]) for w in tokens]
    if len(ids) < max_len:
        ids = [0] * (max_len - len(ids)) + ids
    else:
        ids = ids[-max_len:]
    return ids


def next_word_topk(
    prefix:   str,
    model,
    word2idx: dict,
    idx2word: dict,
    max_len:  int,
    top_k:    int   = 3,
    min_prob: float = 0.005,
) -> list[tuple[str, float]]:
    """Return top_k predicted next words with softmax probabilities."""
    tokens = tokenize(prefix)
    if not tokens:
        return []

    ids = _encode_prefix(tokens, word2idx, max_len)
    with torch.no_grad():
        x     = torch.tensor([ids], dtype=torch.long)
        probs = torch.softmax(model(x), dim=-1)[0]

    probs[word2idx["<PAD>"]] = 0.0
    probs[word2idx["<UNK>"]] = 0.0

    top_probs, top_ids = torch.topk(probs, min(top_k + 5, len(probs)))
    results = []
    for prob, idx in zip(top_probs.tolist(), top_ids.tolist()):
        if prob < min_prob:
            break
        results.append((idx2word[idx], round(prob, 4)))
        if len(results) == top_k:
            break
    return results


def beam_complete(
    prefix:     str,
    model,
    word2idx:   dict,
    idx2word:   dict,
    max_len:    int,
    n_words:    int = 3,
    beam_width: int = 3,
) -> list[tuple[str, float]]:
    """
    Beam search: extend prefix by n_words tokens.
    Returns beam_width completed query strings with their log-scores.
    """
    tokens = tokenize(prefix)
    beams  = [(tokens[:], 0.0)]   # list of (token_list, cumulative_log_prob)

    for _ in range(n_words):
        candidates = []
        for beam_tokens, score in beams:
            ids = _encode_prefix(beam_tokens, word2idx, max_len)
            with torch.no_grad():
                x  = torch.tensor([ids], dtype=torch.long)
                lp = torch.log_softmax(model(x), dim=-1)[0]

            lp[word2idx["<PAD>"]] = float("-inf")
            lp[word2idx["<UNK>"]] = float("-inf")

            top_lp, top_ids = torch.topk(lp, beam_width)
            for lp_val, idx in zip(top_lp.tolist(), top_ids.tolist()):
                candidates.append((beam_tokens + [idx2word[idx]], score + lp_val))

        beams = sorted(candidates, key=lambda x: x[1], reverse=True)[:beam_width]

    n_orig = len(tokens)
    return [
        (prefix.strip() + " " + " ".join(tok[n_orig:]), round(score, 4))
        for tok, score in beams
    ]


# ════════════════════════════════════════════════════════════
# 8.  INFERENCE  (reads trimmed queries → prints top completions)
# ════════════════════════════════════════════════════════════

def run_inference(top_k: int, n_words: int):
    print("\n" + "═"*60)
    print("  INFERENCE MODE")
    print(f"  top_k={top_k}  |  n_words={n_words}  |  beam_width=3")
    print("═"*60)

    model, word2idx, idx2word, max_len = load_saved_model()
    print(f"Model loaded  ← {PATHS['model']}")

    trimmed_queries = load_queries(CFG["trimmed_path"])
    print(f"Input queries : {len(trimmed_queries)} (from {CFG['trimmed_path']})\n")

    for i, prefix in enumerate(trimmed_queries, 1):
        print(f"{'─'*60}")
        print(f"[{i:03d}] \"{prefix}\"")

        # ── next-word top-k ──────────────────────────────────
        nw = next_word_topk(prefix, model, word2idx, idx2word, max_len, top_k=top_k)
        print(f"\n  Top-{top_k} next word(s):")
        if nw:
            for rank, (word, prob) in enumerate(nw, 1):
                bar = "█" * max(1, int(prob * 40))
                print(f"    {rank}. {word:<22} {prob:6.2%}  {bar}")
        else:
            print("    (no predictions above threshold)")

        # ── beam search  → always 3 full completions ─────────
        completions = beam_complete(
            prefix, model, word2idx, idx2word, max_len,
            n_words=n_words, beam_width=3
        )
        print(f"\n  Top-3 completed queries (+{n_words} word(s)):")
        for rank, (completed, score) in enumerate(completions, 1):
            print(f"    {rank}. \"{completed}\"")
            print(f"       log-score = {score:.3f}")
        print()

    print("═"*60)
    print("  Done.")
    print("═"*60)


# ════════════════════════════════════════════════════════════
# 9.  ENTRY POINT
# ════════════════════════════════════════════════════════════

if __name__ == "__main__":
    if args.retrain or not model_exists():
        reason = "--retrain flag set" if args.retrain else "no saved model found"
        print(f"[{reason}] → starting training...")
        train()
    else:
        print(f"Saved model found in '{_sd}' → skipping training.")

    run_inference(top_k=args.top_k, n_words=args.n_words)