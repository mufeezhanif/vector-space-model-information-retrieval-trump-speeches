import os
import time
import streamlit as st

from src.io_utils import load_documents
from src.preprocessing import load_stopwords, preprocess_text
from src.index_vsm import build_vsm_index, save_vsm_index, load_vsm_index
from src.retrieval_vsm import build_query_vector, rank_documents

DATA_DIR = "data/Trump Speechs"
STOPWORD_PATH = "data/Stopword-List.txt"
VSM_INDEX_PATH = "indexes/vsm_index.json"


def build_and_save_index():
    docs = load_documents(DATA_DIR)
    stopwords = load_stopwords(STOPWORD_PATH)
    doc_tokens = {doc_id: preprocess_text(text, stopwords) for doc_id, text in docs.items()}

    tf_idf, idf, df = build_vsm_index(doc_tokens, len(docs))

    os.makedirs("indexes", exist_ok=True)
    save_vsm_index(tf_idf, idf, df, VSM_INDEX_PATH)

    return tf_idf, idf, df, docs, stopwords


def load_index():
    tf_idf, idf, df = load_vsm_index(VSM_INDEX_PATH)
    docs = load_documents(DATA_DIR)
    stopwords = load_stopwords(STOPWORD_PATH)
    return tf_idf, idf, df, docs, stopwords


def ensure_index(force_rebuild=False):
    if force_rebuild or not os.path.exists(VSM_INDEX_PATH):
        return build_and_save_index()
    return load_index()


def search_vsm(query_text, tf_idf, idf, stopwords, alpha):
    query_vec = build_query_vector(query_text, stopwords, idf)
    ranked = rank_documents(query_vec, tf_idf, alpha=alpha)
    return ranked, query_vec


def main():
    st.set_page_config(page_title="VSM IR System", layout="wide")
    st.title("Vector Space Model IR on Trump Speeches")

    # Sidebar
    with st.sidebar:
        st.header("Index Controls")
        rebuild = st.button("Rebuild Index")
        st.markdown("---")
        st.markdown("### Preprocessing Pipeline")
        st.write("- Case Folding (lowercase)")
        st.write("- Stopword Removal")
        st.write("- Lemmatization (WordNet)")
        st.markdown("---")
        alpha = st.number_input("Alpha Threshold", min_value=0.0, max_value=1.0, value=0.005, step=0.001, format="%.4f")
        st.markdown("---")
        st.markdown("### Query Examples")
        st.code("massive inflow of refugees", language=None)
        st.code("pakistan afghanistan", language=None)
        st.code("Hillary Clinton", language=None)
        st.code("American Energy Revolution", language=None)

    # Load or rebuild index
    with st.spinner("Loading index..."):
        tf_idf, idf, df, docs, stopwords = ensure_index(force_rebuild=rebuild)

    st.success(f"Index loaded: {len(idf)} terms, {len(docs)} documents")

    # Query input
    query_text = st.text_input("Enter Query", value="massive inflow of refugees")

    if st.button("Search", type="primary"):
        if not query_text.strip():
            st.error("Please enter a query.")
            return

        t0 = time.perf_counter()
        try:
            ranked, query_vec = search_vsm(query_text, tf_idf, idf, stopwords, alpha)
            elapsed = (time.perf_counter() - t0) * 1000

            # Results header
            st.subheader(f"Results — {len(ranked)} document(s) above alpha={alpha}")
            st.caption(f"Execution time: {elapsed:.2f} ms")

            # Query analysis
            with st.expander("Query Analysis", expanded=False):
                terms = preprocess_text(query_text, stopwords)
                st.write("**Preprocessed terms:**", terms)
                st.write("**Query vector (non-zero terms):**")
                for term, weight in sorted(query_vec.items(), key=lambda x: -x[1]):
                    st.write(f"  `{term}`: {weight:.4f}")

            # Display ranked results
            if ranked:
                doc_ids_str = ", ".join(f"speech_{did}" for did, _ in ranked)
                st.write(f"**Matched Document IDs:** {doc_ids_str}")
                st.write(f"**Count:** {len(ranked)}")

                st.markdown("---")
                for rank, (did, score) in enumerate(ranked, 1):
                    with st.expander(f"#{rank}  speech_{did}.txt  —  score: {score:.6f}"):
                        text = docs.get(did, "")
                        preview = text[:500] + ("..." if len(text) > 500 else "")
                        st.text(preview)
            else:
                st.info("No documents matched the query above the alpha threshold.")

        except Exception as e:
            st.error(f"Unexpected error: {e}")


if __name__ == "__main__":
    main()