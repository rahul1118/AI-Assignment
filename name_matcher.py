# name_matcher.py
from rapidfuzz import fuzz
from rapidfuzz import process
try:
    from sentence_transformers import SentenceTransformer
    import numpy as np
    sbert = SentenceTransformer('all-MiniLM-L6-v2')  # small, fast
except Exception:
    sbert = None
    np = None

# Prepare at least 30 names (can be extended)
NAMES = [
    "Geetha", "Gita", "Gitu", "Geeta", "Githa", "Geetha Devi", "Geethanjali",
    "Geetika", "Gita Kumari", "Githa Rani", "Gitanjali", "Githa Devi", "Geet",
    "Githa Sharma", "Githa Rao", "Githa Patel", "Gita Sharma", "Ghee", "Gitan",
    "Geetika Singh", "Gina", "Gino", "Geet", "Geetanjali", "Githa K", "Geetha K",
    "Gitu K", "Gita P", "Gita R", "Gita S", "Gita T", "Geetha R", "Gita Devi",
    "Gitan", "Gittu", "Getha"
]

# Optional: precompute embeddings if SBERT available
if sbert is not None:
    _name_embeddings = sbert.encode(NAMES, convert_to_tensor=False)
else:
    _name_embeddings = None

def fuzzy_matches(query, top_k=10):
    """
    Return top_k matches from NAMES using rapidfuzz token_sort_ratio.
    Returns list of (name, score).
    """
    results = process.extract(query, NAMES, scorer=fuzz.token_sort_ratio, limit=top_k)
    # process.extract returns tuples (name, score, idx)
    return [(r[0], r[1]) for r in results]

def embedding_matches(query, top_k=10):
    """
    If sentence-transformers is available, return cosine-similarity ranked names.
    """
    if sbert is None:
        raise RuntimeError("SentenceTransformer not available.")
    q_emb = sbert.encode([query], convert_to_tensor=False)[0]
    # cosine similarity
    def cos(a, b):
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    scores = [(name, cos(q_emb, emb)) for name, emb in zip(NAMES, _name_embeddings)]
    scores_sorted = sorted(scores, key=lambda x: x[1], reverse=True)[:top_k]
    return scores_sorted

if __name__ == "__main__":
    import argparse, json
    parser = argparse.ArgumentParser(description="Name Matcher CLI")
    parser.add_argument("name", help="Name to match")
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument("--method", choices=["fuzzy","embed"], default="fuzzy")
    args = parser.parse_args()
    if args.method == "fuzzy":
        out = fuzzy_matches(args.name, args.top)
        print("Best match (fuzzy):", out[0])
        print("Top matches:")
        print(json.dumps(out, indent=2))
    else:
        if sbert is None:
            print("Embedding method not available because sentence-transformers couldn't load.")
        else:
            out = embedding_matches(args.name, args.top)
            print("Best match (embedding):", out[0])
            print("Top matches:")
            print(json.dumps(out, indent=2))
