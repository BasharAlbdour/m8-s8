import json
from typing import Callable

import weaviate
from sentence_transformers import SentenceTransformer

from retrieval_helpers import (
    bm25_search,
    dense_search,
    hybrid_search,
)

from router import routed_search


def evaluate_retriever(eval_path: str,search_fn: Callable,k_values=(5, 10),) -> dict:

    with open(eval_path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]

    max_k = max(k_values)

    hits5 = []
    hits10 = []
    rr_scores = []

    by_type = {}

    for row in rows:
        query = row["query"]
        gold = row["gold_doc_id"]
        qtype = row.get("query_type", "unknown")

        if qtype not in by_type:
            by_type[qtype] = {
                "hits5": [],
                "hits10": [],
                "rr": [],
            }

        returned = search_fn(query, max_k)

        hit5 = 1 if gold in returned[:5] else 0
        hit10 = 1 if gold in returned[:10] else 0

        if gold in returned:
            rank = returned.index(gold) + 1  # 1-indexed
            rr = 1.0 / rank
        else:
            rr = 0.0

        hits5.append(hit5)
        hits10.append(hit10)
        rr_scores.append(rr)

        by_type[qtype]["hits5"].append(hit5)
        by_type[qtype]["hits10"].append(hit10)
        by_type[qtype]["rr"].append(rr)

    def mean(lst):
        return sum(lst) / len(lst) if lst else 0.0

    return {
        "recall@5": mean(hits5),
        "recall@10": mean(hits10),
        "mrr": mean(rr_scores),
        "by_type": {
            qtype: {
                "recall@5": mean(vals["hits5"]),
                "recall@10": mean(vals["hits10"]),
                "mrr": mean(vals["rr"]),
            }
            for qtype, vals in by_type.items()
        },
    }


client = weaviate.Client("http://localhost:8080")
embedder = SentenceTransformer("all-MiniLM-L6-v2")

EVAL = "data/retrieval_eval.jsonl"

retrievers = [
    ("BM25", lambda q, k: bm25_search(client, q, k)),
    ("Dense", lambda q, k: dense_search(client, q, k, embedder)),
    ("Hybrid", lambda q, k: hybrid_search(client, q, k, embedder, alpha=0.5)),
    ("Routed", lambda q, k: routed_search(client, q, k, embedder)),
]

print("=" * 70)
print("RETRIEVAL EVALUATION")
print("=" * 70)

for name, fn in retrievers:

    metrics = evaluate_retriever(EVAL, fn)

    print("\n" + "=" * 70)
    print(name)
    print("=" * 70)

    print(f"recall@5  : {metrics['recall@5']:.3f}")
    print(f"recall@10 : {metrics['recall@10']:.3f}")
    print(f"mrr       : {metrics['mrr']:.3f}")

    print("\nBy Query Type:")

    for qtype, vals in metrics["by_type"].items():
        print(
            f"  {qtype:12s}"
            f" recall@5={vals['recall@5']:.3f}"
            f" recall@10={vals['recall@10']:.3f}"
            f" mrr={vals['mrr']:.3f}"
        )