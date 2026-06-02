# Routing Report — Module 8 Tuesday Stretch
 
## 1. Per-Query-Type Classifier Accuracy
 
The classifier uses an **embedding-similarity approach**. Three sets of 10
labeled exemplar queries were defined — one set each for `factoid`, `semantic`,
and `mixed` query types. At module load time, each set is encoded with
`all-MiniLM-L6-v2` and averaged into a centroid vector. At inference time,
the incoming query is embedded and assigned to the nearest centroid by cosine
similarity.
 
The `factoid` exemplars consist of queries containing specific version strings,
hex literals, long identifiers, or named API symbols — patterns that appear in
exactly one corpus document and are best retrieved by exact lexical match
(BM25). The `semantic` exemplars cover short conversational questions,
imperative how-to phrases, and conceptual paraphrastic queries where the
surface form shares little with the gold document. The `mixed` exemplars are
deliberately positioned in between: they are conceptual but reference a
technical domain (distributed systems, concurrency, architecture tradeoffs),
keeping the centroid equidistant from both poles.
 
Accuracy was measured on a 20-query held-out slice (rows 41–60 of
`retrieval_eval.jsonl`, never used to design the exemplars):
 
| Query type | Correct | Total | Accuracy |
|---|---|---|---|
| factoid | 9 | 10 | 90.0% |
| paraphrastic (→ semantic) | 10 | 10 | 100.0% |
| **Overall** | **19** | **20** | **95.0%** |
 
The single factoid miss (*"What does Link2sd say the components are when moving
an app?"*) was routed to `mixed`. The query lacks a numeric version string or
hex literal, so its embedding drifts toward the mixed centroid. This is an
acceptable edge case: hybrid search still retrieves most documents, so the
retrieval penalty is moderate.
 
## 2. Routed Retriever Metrics
 
| Retriever | recall@5 | recall@10 | MRR |
|---|---|---|---|
| BM25 (baseline) | 0.567 | 0.650 | 0.548 |
| Dense (baseline) | 0.900 | 0.933 | 0.670 |
| Hybrid α=0.5 (baseline) | 0.833 | 0.967 | 0.694 |
| **Routed** | **0.900** | **0.967** | **0.735** |
 
Per-query-type breakdown:
 
| Retriever | Type | recall@5 | recall@10 | MRR |
|---|---|---|---|---|
| BM25 | factoid | 1.000 | 1.000 | 0.983 |
| BM25 | paraphrastic | 0.133 | 0.300 | 0.113 |
| Dense | factoid | 0.833 | 0.867 | 0.766 |
| Dense | paraphrastic | 0.967 | 1.000 | 0.575 |
| Hybrid | factoid | 0.967 | 1.000 | 0.947 |
| Hybrid | paraphrastic | 0.700 | 0.933 | 0.442 |
| Routed | factoid | 1.000 | 1.000 | 0.983 |
| Routed | paraphrastic | 0.800 | 0.933 | 0.487 |
 
The router matches Dense on recall@5 (0.900), matches Hybrid on recall@10
(0.967), and **outperforms every baseline on MRR** (0.735 vs. Hybrid's 0.694).
 
## 3. When Does Routing Win, When Does It Lose, Why
 
**Routing wins on factoid queries.** For queries like *"How does the
0x55555555 mask work in the OpenJDK Integer.bitCount popcount implementation?"*
or *"What is the AskDeveloperIfThereIsDocumentationLyingSomewhereAround
pseudocode about?"*, BM25 achieves recall@5 = 1.000 and MRR = 0.983. Dense
drops to MRR = 0.766 on factoid because the rare identifier is not well
represented in the embedding space — `all-MiniLM-L6-v2` was not trained to
distinguish `0x55555555` from other hex literals semantically. By routing these
queries to BM25, the router captures the lexical exactness that dense retrieval
misses, recovering 16.5 MRR points on factoid compared to pure dense.
 
**Routing wins on MRR overall** because correctly dispatched factoid queries
land at rank 1 almost every time, pulling the mean reciprocal rank above every
baseline. No single retriever achieves this because BM25 collapses on
paraphrastic (MRR = 0.113) while dense leaves MRR on the table for factoid.
 
**Routing loses on some paraphrastic queries** compared to pure dense (0.800
vs. 0.967 recall@5). The failure mode is classifier error: short technical
questions such as *"How to make my page load faster?"* or *"Is SEO affected
when the URL changes from .php?"* share surface vocabulary with mixed exemplars
(systems, tradeoffs, technical context) and are routed to hybrid instead of
dense. Hybrid then underperforms dense on paraphrastic by design, since its
BM25 component introduces noise when there is no lexical overlap with the gold
document.
 
**Three improvements would raise the ceiling.** First, adding a lightweight
confidence threshold — falling back to hybrid whenever the gap between the top
two centroid scores is below a margin — would reduce hard misclassifications.
Second, fine-tuning the exemplar sets on a stratified sample from the actual
corpus domain (Stack Exchange Q&A) would tighten the factoid/semantic boundary
for short imperative queries. Third, replacing centroid similarity with a
small trained classifier (logistic regression over frozen embeddings) on 50–100
labeled queries would provide a more robust decision boundary than distance to
hand-crafted centroids.