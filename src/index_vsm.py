import json
import math
from collections import defaultdict, Counter
from typing import Dict, List, Tuple


def compute_tf(tokens: List[str]) -> Dict[str, int]:
    return dict(Counter(tokens))


def build_vsm_index(
    doc_tokens: Dict[str, List[str]],
    total_docs: int,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, float], Dict[str, int]]:
    """
    Build a tf-idf weighted index from preprocessed document tokens.

    Returns:
        tf_idf   - {doc_id: {term: tf_idf_weight}}
        idf      - {term: idf_value}
        df       - {term: document_frequency}
    """
    # compute document frequency for each term
    df = defaultdict(int)
    doc_tf = {}

    for doc_id, tokens in doc_tokens.items():
        tf = compute_tf(tokens)
        doc_tf[doc_id] = tf
        for term in tf:
            df[term] += 1

    df = dict(df)

    # compute idf = log(N / df_t)
    idf = {}
    for term, freq in df.items():
        idf[term] = math.log(total_docs / freq)

    # compute tf*idf for each document
    tf_idf = {}
    for doc_id, tf in doc_tf.items():
        weights = {}
        for term, count in tf.items():
            weights[term] = count * idf[term]
        tf_idf[doc_id] = weights

    return tf_idf, idf, df


def save_vsm_index(tf_idf, idf, df, path: str) -> None:
    data = {
        "tf_idf": tf_idf,
        "idf": idf,
        "df": df,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_vsm_index(path: str):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["tf_idf"], data["idf"], data["df"]
