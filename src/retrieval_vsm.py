import math
from typing import Dict, List, Tuple

from src.preprocessing import preprocess_text


def build_query_vector(query_text: str, stopwords, idf: Dict[str, float]) -> Dict[str, float]:
    """Represent the query in the same tf-idf space as the documents."""
    tokens = preprocess_text(query_text, stopwords)
    
    # compute tf for query terms
    tf = {}
    for tok in tokens:
        tf[tok] = tf.get(tok, 0) + 1

    # weight by idf (terms not in corpus get 0 weight)
    query_vec = {}
    for term, count in tf.items():
        if term in idf:
            query_vec[term] = count * idf[term]
    
    return query_vec


def cosine_similarity(vec_a: Dict[str, float], vec_b: Dict[str, float]) -> float:
    """Compute cosine similarity between two sparse vectors (dicts)."""
    # dot product over shared keys
    dot = 0.0
    for term in vec_a:
        if term in vec_b:
            dot += vec_a[term] * vec_b[term]

    if dot == 0.0:
        return 0.0

    mag_a = math.sqrt(sum(v * v for v in vec_a.values()))
    mag_b = math.sqrt(sum(v * v for v in vec_b.values()))

    if mag_a == 0 or mag_b == 0:
        return 0.0

    return dot / (mag_a * mag_b)


def rank_documents(
    query_vec: Dict[str, float],
    tf_idf: Dict[str, Dict[str, float]],
    alpha: float = 0.005,
) -> List[Tuple[str, float]]:
    """
    Compute cosine similarity of query against all documents.
    Return ranked list of (doc_id, score) filtered by alpha threshold.
    """
    scores = []
    for doc_id, doc_vec in tf_idf.items():
        sim = cosine_similarity(query_vec, doc_vec)
        if sim >= alpha:
            scores.append((doc_id, sim))

    # sort by score descending, then by doc_id ascending for ties
    scores.sort(key=lambda x: (-x[1], int(x[0])))
    return scores
