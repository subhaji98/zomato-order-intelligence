# Part D2 - Help Center Retrieval Index

## Objective

Create a persistent ChromaDB index for help-center retrieval.

## Source Dataset

- Source: `data/help_center.json`
- Documents indexed: 18
- Unique document IDs: 18

## Vectorization

- Method: TF-IDF
- Library: scikit-learn
- N-grams: unigram and bigram
- Normalization: L2
- Vector dimensions: 449

## Vector Database

- Database: ChromaDB
- Collection: `zomato_help_center`
- Distance metric: cosine
- Persistent directory: `models/chroma_help_center`

## Verification

- Stored document count: 18
- Database reopened successfully: Yes
- Sample query executed successfully: Yes
- Returned documents: 3

## Sample Query

My UPI payment was debited but no order was placed.

## Retrieved Results

- Rank 1: ZPOL-PY-01 (distance: 0.6626)
- Rank 2: ZPOL-RF-02 (distance: 0.8864)
- Rank 3: ZPOL-SF-02 (distance: 0.9383)

## Generated Artifacts

- `models/chroma_help_center/`
- `models/partD2_tfidf_vectorizer.joblib`
- `data/partD2_sample_retrieval.csv`
- `reports/partD2_retrieval_index_report.md`

## Limitations

TF-IDF represents lexical similarity rather than deep semantic
similarity. Questions using unfamiliar wording may retrieve
less relevant documents. Retrieval quality will be measured
against the golden question set in the next evaluation stage.
