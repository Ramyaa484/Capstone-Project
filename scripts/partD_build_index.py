import json
from pathlib import Path

import chromadb
import numpy as np
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384
COLLECTION_NAME = "help_center"

DATA_PATH = Path("data/help_center.json")
STORE_PATH = Path("chroma_store")



def load_corpus():
    records = json.loads(
        DATA_PATH.read_text(encoding="utf-8-sig")
    )

    ids = [record["doc_id"] for record in records]
    texts = [record["text"] for record in records]

    documents = [
        f"{doc_id}: {text}"
        for doc_id, text in zip(ids, texts)
    ]

    metadata = [
        {"category": doc_id.split("-")[1]}
        for doc_id in ids
    ]

    assert len(records) == 18
    assert len(set(ids)) == 18

    return ids, texts, documents, metadata


def verify_chunks(texts, documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=0
    )

    text_chunks = [
        splitter.split_text(text)
        for text in texts
    ]

    indexed_chunks = [
        splitter.split_text(document)
        for document in documents
    ]

    assert all(len(chunks) == 1 for chunks in text_chunks)
    assert all(len(chunks) == 1 for chunks in indexed_chunks)

    print("Longest policy text:", max(map(len, texts)))
    print("Longest indexed string:", max(map(len, documents)))

    print(
        "Policy text chunks:",
        sum(map(len, text_chunks))
    )

    print(
        "Indexed document chunks:",
        sum(map(len, indexed_chunks))
    )

    print("Chunk verification PASSED")



def load_embedding_model():
    return SentenceTransformer(
        MODEL_NAME,
        device="cpu"
    )


def encode_texts(model, texts):
    vectors = model.encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False
    )

    assert vectors.shape == (
        len(texts),
        EMBEDDING_DIMENSION
    )

    assert np.isfinite(vectors).all()

    norms = np.linalg.norm(vectors, axis=1)

    np.testing.assert_allclose(
        norms,
        np.ones(len(texts)),
        atol=1e-6,
        rtol=0
    )

    return vectors



def build_index():
    print("PART D - TASK 2: RETRIEVAL INDEX")

    ids, texts, documents, metadata = load_corpus()

    print("Total documents:", len(documents))

    verify_chunks(texts, documents)

    print("\nLoading embedding model:", MODEL_NAME)

    model = load_embedding_model()

    vectors = encode_texts(model, documents)

    norms = np.linalg.norm(vectors, axis=1)

    print("Embedding shape:", vectors.shape)
    print("Minimum vector norm:", float(norms.min()))
    print("Maximum vector norm:", float(norms.max()))

    print("Embedding dimension verification PASSED")
    print("Unit vector verification PASSED")

    client = chromadb.PersistentClient(
        path=str(STORE_PATH)
    )

    existing_names = [
        collection.name
        for collection in client.list_collections()
    ]

    if COLLECTION_NAME in existing_names:
        client.delete_collection(COLLECTION_NAME)

    collection = client.create_collection(
        name=COLLECTION_NAME,
        configuration={
            "hnsw": {
                "space": "cosine"
            }
        },
        embedding_function=None
    )

    collection.add(
        ids=ids,
        documents=documents,
        embeddings=vectors.tolist(),
        metadatas=metadata
    )

    count = collection.count()

    print("\nCollection name:", COLLECTION_NAME)
    print("Distance metric: cosine")
    print("Collection count:", count)


    assert count == 18

    query = "How long does a refund take?"

    query_vector = encode_texts(
        model,
        [query]
    )

    results = collection.query(
        query_embeddings=query_vector.tolist(),
        n_results=3,
        where={"category": "RF"},
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    print("\nMETADATA-FILTERED QUERY")
    print("Query:", query)
    print("Category filter: RF")

    assert len(results["ids"][0]) == 3

    for rank, (doc_id, document, meta, distance) in enumerate(
        zip(
            results["ids"][0],
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0]
        ),
        start=1
    ):
        assert meta["category"] == "RF"

        similarity = 1.0 - float(distance)

        print(f"\nRank: {rank}")
        print("Document ID:", doc_id)
        print("Category:", meta["category"])
        print(f"Cosine distance: {distance:.6f}")
        print(f"Cosine similarity: {similarity:.6f}")
        print("Document:", document)
    
    print("\nMetadata filter verification PASSED")
    print("Index stored in:", STORE_PATH)
    print("Retrieval index verification PASSED")


if __name__ == "__main__":
    build_index()