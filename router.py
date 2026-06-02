"""Module 8 — Tuesday Stretch (Honors Track): Query Router.

Build a routing layer that classifies an incoming query into one of three
types and dispatches it to a different retrieval pipeline:
    factoid (rare entity, date, figure) -> BM25
    semantic (paraphrastic, descriptive) -> dense
    mixed / unknown -> hybrid (alpha=0.5)
"""

from __future__ import annotations
import weaviate
from retrieval_helpers import bm25_search, dense_search, hybrid_search
import numpy as np
from sentence_transformers import SentenceTransformer
embedder = SentenceTransformer("all-MiniLM-L6-v2")

FACTOID_EXAMPLES = [
    "How does the 0x55555555 mask work in the OpenJDK Integer.bitCount popcount implementation?",
    "What is the AskDeveloperIfThereIsDocumentationLyingSomewhereAround pseudocode about?",
    "What is the Chromium 21.0.1180.81 SSL warnings issue when downloading APKs on Linux?",
    "What is the EmissionFactorIndirectBackgroundVolatisation enum value in this nitrogen-loss code?",
    "How do I set up ad-blocking with the 127.0.0.1 hosts-file localhost technique on Android?",
    "What is the Composite Specification IsSatisfiedBy method that returns a boolean?",
    "What causes an EXC_BAD_ACCESS error on iOS during app testing with PhoneGap?",
    "How does the ChankeyPathak blogspot blog relate to PageRank-preserving canonical redirects?",
    "How do I install Cyanogenmod 10.1-20130714-NIGHTLY-i9300 on my Samsung Galaxy S3?",
    "How do I unbrick the bootloader after a 3.4.0-bricked-hammerhead kernel flash?",
]

SEMANTIC_EXAMPLES = [
    "Getting Overwhelmed: Tips for noobs",
    "What kind of programming languages have the highest pedagogical value?",
    "Turn away a bug if no reproducible test case exists?",
    "Joel Test: Quiet working space as a developer?",
    "Should organizations penalize developers for defect reports filed against their code?",
    "How can I sell a legacy program rewrite to the business?",
    "Android Jelly Bean: fix search button",
    "Can I change the way photos are numbered?",
    "Why is an android ROM device specific?",
    "adb: device shows as unauthorized, how to fix?",
]

MIXED_EXAMPLES = [
    "How do reproducible test cases improve the effectiveness of debugging complex systems?",
    "What impact do canonical redirects have on long-term SEO strategy?",
    "When are overload patterns preferable to alternative API design approaches?",
    "How do SSL warning mechanisms affect user trust and application security?",
    "Why use bit manipulation instead of simpler approaches for counting bits?",
    "How do design patterns influence software quality and team productivity?",
    "When does caching help more than optimizing database queries?",
    "How does memory management differ between interpreted and compiled languages?",
    "What tradeoffs exist between microservices and monolithic architectures?",
    "How does test coverage percentage relate to actual software reliability?",
]

factoid_centroid = np.mean(
    embedder.encode(
        FACTOID_EXAMPLES,
        convert_to_numpy=True
    ),
    axis=0
)

semantic_centroid = np.mean(
    embedder.encode(
        SEMANTIC_EXAMPLES,
        convert_to_numpy=True
    ),
    axis=0
)

mixed_centroid = np.mean(
    embedder.encode(
        MIXED_EXAMPLES,
        convert_to_numpy=True
    ),
    axis=0
)


def cosine_similarity(a, b):
    return np.dot(a, b) / (
        np.linalg.norm(a) * np.linalg.norm(b)
    )


def classify_query(query: str) -> str:
    """Return one of "factoid", "semantic", "mixed".

    Two valid implementations are accepted (pick one and explain in
    routing_report.md):

      Rule-based: heuristics over query length, presence of named entities
      (regex for capitalized multi-word phrases), presence of digits,
      exact-phrase quotes.

      Embedding-similarity-based: maintain three labeled exemplar query sets
      (10 each); embed the incoming query; classify to the nearest exemplar
      centroid in embedding space.
    """
    # TODO: implement either rule-based or embedding-based classifier
    q_vec = embedder.encode(query,convert_to_numpy=True)

    scores = {
        "factoid": cosine_similarity(q_vec, factoid_centroid),
        "semantic": cosine_similarity(q_vec, semantic_centroid),
        "mixed": cosine_similarity(q_vec, mixed_centroid),
    }

    return max(scores, key=scores.get)
    


def routed_search(client: weaviate.Client, query: str, k: int, embedder) -> list[str]:
    """Dispatch to BM25 / dense / hybrid based on classify_query(query).

    Return the ordered list of doc_id strings, length <= k.
    """
    # TODO: kind = classify_query(query)
    # TODO: dispatch:
    #         "factoid"  -> bm25_search(client, query, k)
    #         "semantic" -> dense_search(client, query, k, embedder)
    #         else       -> hybrid_search(client, query, k, embedder, alpha=0.5)
    kind = classify_query(query)
    if kind == "factoid":
        return bm25_search(client, query, k)
    elif kind == "semantic":
        return dense_search(client, query, k, embedder)
    else:
        return hybrid_search(client, query, k, embedder, alpha=0.5)
