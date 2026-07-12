# VSM IR System — Trump Speeches

Information Retrieval Assignment 2. Implements a Vector Space Model (VSM) retrieval system over 56 Trump speech documents.

## Approach

**Preprocessing:** Custom tokenizer (alphanumeric-only) → lowercase → stopword removal → NLTK WordNetLemmatizer. Same pipeline applied to both documents and queries.

**TF-IDF Index:** For each term in each document, computes tf*idf weight where tf is the raw term frequency and idf = log(N/df). The index is saved/loaded as JSON.

**Query Processing:** The query is represented as a tf-idf vector in the same space as the documents. Cosine similarity is computed between the query vector and every document vector. Results are ranked by similarity score and filtered by an alpha threshold (default 0.005).

## Structure

```
src/
  preprocessing.py   # tokenizer, stopword removal, lemmatization
  io_utils.py        # document loader
  index_vsm.py       # build/save/load tf-idf index
  retrieval_vsm.py   # query vectorization, cosine similarity, ranking
  evaluate.py        # batch test runner
app.py               # Streamlit UI
indexes/             # saved JSON index files
data/                # speeches + stopword list + query list
```

## Running

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the Streamlit app (indexes are built automatically on first launch)
streamlit run app.py

# 3. Or run evaluation tests against Query List
python -m src.evaluate
```

## Query Formats

| Type | Example |
|------|---------|
| Simple Boolean | `actions AND wanted` |
| NOT | `NOT hammer` |
| Complex Boolean | `biggest AND ( near OR box )` |
| Proximity | `after years /1` |

