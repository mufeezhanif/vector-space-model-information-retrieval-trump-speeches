import os
import time

from src.io_utils import load_documents
from src.preprocessing import load_stopwords, preprocess_text
from src.index_vsm import build_vsm_index, save_vsm_index, load_vsm_index
from src.retrieval_vsm import build_query_vector, rank_documents

DATA_DIR = "data/Trump Speechs"
STOPWORD_PATH = "data/Stopword-List.txt"
VSM_INDEX_PATH = "indexes/vsm_index.json"
ALPHA = 0.005


def print_result(query, ranked):
    print("=" * 60)
    print(f"Query: {query}")
    print(f"Count: {len(ranked)}")
    doc_ids = [did for did, _ in ranked]
    print(f"Docs:  {doc_ids}")
    # show top-5 scores
    for did, score in ranked[:5]:
        print(f"  speech_{did}: {score:.6f}")
    if len(ranked) > 5:
        print(f"  ... ({len(ranked) - 5} more)")
    print()


def run_all_tests():
    docs = load_documents(DATA_DIR)
    stopwords = load_stopwords(STOPWORD_PATH)

    # Build or load index
    if not os.path.exists(VSM_INDEX_PATH):
        print("Building VSM index...")
        t0 = time.perf_counter()
        doc_tokens = {doc_id: preprocess_text(text, stopwords) for doc_id, text in docs.items()}
        tf_idf, idf, df = build_vsm_index(doc_tokens, len(docs))
        os.makedirs("indexes", exist_ok=True)
        save_vsm_index(tf_idf, idf, df, VSM_INDEX_PATH)
        print(f"Index build time: {(time.perf_counter() - t0) * 1000:.2f} ms")
    else:
        print("Loading VSM index from disk...")
        tf_idf, idf, df = load_vsm_index(VSM_INDEX_PATH)

    # Queries from the assignment query list
    queries = [
        "massive inflow of refugees",
        "pakistan afghanistan",
        "Hillary Clinton",
        "personnel policies",
        "united plane",
        "develop solutions",
        "developments praised",
        "muslims",
        "American Energy Revolution",
        "Future of new America",
        "Hillary clinton is the worst looser",
        "no patience for injustice",
        "Global interests",
        "pakistan afghanistan aid",
        "biggest plane wanted hour",
        "near architect box",
        "peaceful change",
    ]

    print(f"\n--- VSM Queries (alpha={ALPHA}) ---\n")
    for q in queries:
        query_vec = build_query_vector(q, stopwords, idf)
        ranked = rank_documents(query_vec, tf_idf, alpha=ALPHA)
        print_result(q, ranked)


if __name__ == "__main__":
    run_all_tests()