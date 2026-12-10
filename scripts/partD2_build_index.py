
from pathlib import Path
import json
import shutil

import chromadb
import joblib
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

SOURCE_FILE = DATA_DIR / "help_center.json"
INDEX_DIR = MODELS_DIR / "chroma_help_center"
VECTORIZER_FILE = MODELS_DIR / "partD2_tfidf_vectorizer.joblib"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Load and validate help-center documents
# --------------------------------------------------

with open(SOURCE_FILE, "r", encoding="utf-8") as file:
    documents = json.load(file)

if len(documents) != 18:
    raise ValueError(
        f"Expected 18 documents, found {len(documents)}."
    )

doc_ids = [item["doc_id"] for item in documents]
texts = [item["text"].strip() for item in documents]

if len(set(doc_ids)) != len(doc_ids):
    raise ValueError("Duplicate document IDs found.")

if any(not doc_id for doc_id in doc_ids):
    raise ValueError("A document has an empty ID.")

if any(not text for text in texts):
    raise ValueError("A document has empty text.")

print("Loaded documents:", len(documents))
print("Unique document IDs:", len(set(doc_ids)))


# --------------------------------------------------
# 3. Generate TF-IDF document vectors
# --------------------------------------------------

vectorizer = TfidfVectorizer(
    lowercase=True,
    strip_accents="unicode",
    ngram_range=(1, 2),
    sublinear_tf=True,
    norm="l2",
)

document_vectors = vectorizer.fit_transform(texts).toarray()

if document_vectors.shape[0] != len(documents):
    raise ValueError("Document vector count mismatch.")

if document_vectors.shape[1] == 0:
    raise ValueError("Empty vector representation.")

joblib.dump(vectorizer, VECTORIZER_FILE)

print("Vector shape:", document_vectors.shape)
print("Vectorizer saved:", VECTORIZER_FILE)


# --------------------------------------------------
# 4. Create persistent ChromaDB database
# --------------------------------------------------

if INDEX_DIR.exists():
    shutil.rmtree(INDEX_DIR)

client = chromadb.PersistentClient(
    path=str(INDEX_DIR)
)

collection = client.create_collection(
    name="zomato_help_center",
    metadata={
        "description": "Zomato help-center retrieval index",
        "hnsw:space": "cosine",
        "embedding_method": "scikit-learn TF-IDF",
    },
    embedding_function=None,
)


# --------------------------------------------------
# 5. Insert documents and vectors
# --------------------------------------------------

collection.add(
    ids=doc_ids,
    documents=texts,
    embeddings=document_vectors.tolist(),
    metadatas=[
        {"doc_id": doc_id}
        for doc_id in doc_ids
    ],
)

print("\nDocuments inserted:", collection.count())


# --------------------------------------------------
# 6. Verify persistence by reopening the database
# --------------------------------------------------

del collection
del client

reopened_client = chromadb.PersistentClient(
    path=str(INDEX_DIR)
)

reopened_collection = reopened_client.get_collection(
    name="zomato_help_center",
    embedding_function=None,
)

stored_count = reopened_collection.count()

assert stored_count == 18, (
    f"Expected 18 stored documents, found {stored_count}."
)


# --------------------------------------------------
# 7. Test retrieval with a sample question
# --------------------------------------------------

test_question = "My UPI payment was debited but no order was placed."

loaded_vectorizer = joblib.load(VECTORIZER_FILE)

query_vector = loaded_vectorizer.transform(
    [test_question]
).toarray().tolist()

results = reopened_collection.query(
    query_embeddings=query_vector,
    n_results=3,
    include=["documents", "metadatas", "distances"],
)

print("\nSample retrieval question:")
print(test_question)

print("\nTop 3 retrieved documents:")

retrieved_rows = []

for i in range(len(results["ids"][0])):
    doc_id = results["ids"][0][i]
    text = results["documents"][0][i]
    distance = results["distances"][0][i]

    retrieved_rows.append({
        "rank": i + 1,
        "doc_id": doc_id,
        "distance": distance,
        "text": text,
    })

    print(f"\nRank: {i + 1}")
    print("Document ID:", doc_id)
    print("Distance:", round(distance, 4))
    print("Text:", text)

retrieved_df = pd.DataFrame(retrieved_rows)

retrieved_df.to_csv(
    DATA_DIR / "partD2_sample_retrieval.csv",
    index=False,
)


# --------------------------------------------------
# 8. Generate build report
# --------------------------------------------------

report = f"""# Part D2 - Help Center Retrieval Index

## Objective

Create a persistent ChromaDB index for help-center retrieval.

## Source Dataset

- Source: `data/help_center.json`
- Documents indexed: {len(documents)}
- Unique document IDs: {len(set(doc_ids))}

## Vectorization

- Method: TF-IDF
- Library: scikit-learn
- N-grams: unigram and bigram
- Normalization: L2
- Vector dimensions: {document_vectors.shape[1]}

## Vector Database

- Database: ChromaDB
- Collection: `zomato_help_center`
- Distance metric: cosine
- Persistent directory: `models/chroma_help_center`

## Verification

- Stored document count: {stored_count}
- Database reopened successfully: Yes
- Sample query executed successfully: Yes
- Returned documents: {len(retrieved_rows)}

## Sample Query

{test_question}

## Retrieved Results

"""

for item in retrieved_rows:
    report += (
        f"- Rank {item['rank']}: {item['doc_id']} "
        f"(distance: {item['distance']:.4f})\n"
    )

report += """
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
"""

report_file = REPORTS_DIR / "partD2_retrieval_index_report.md"

report_file.write_text(report, encoding="utf-8")


# --------------------------------------------------
# 9. Final verification
# --------------------------------------------------

assert reopened_collection.count() == 18
assert len(retrieved_rows) == 3
assert VECTORIZER_FILE.exists()
assert report_file.exists()

print("\nVerification: PASS")
print("ChromaDB persistence: PASS")
print("Document count: 18")
print("Vectorizer reload: PASS")
print("Sample retrieval: PASS")

print("\nPart D2 retrieval index built successfully.")
