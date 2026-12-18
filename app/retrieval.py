import json
import re
from collections import defaultdict
from pathlib import Path

import chromadb
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import (
    SentenceTransformer,
    CrossEncoder,
)


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

RERANKER_NAME = "cross-encoder/ms-marco-MiniLM-L6-v2"

COLLECTION_NAME = "help_center"
STORE_PATH = Path("chroma_store")
DATA_PATH = Path("data/help_center.json")

TOP_K = 10
RRF_K = 60


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def reciprocal_rank_fusion(
        dense_ids,
        bm25_ids,
        k=RRF_K,
):
    scores = defaultdict(float)

    for ranking in (dense_ids, bm25_ids):
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] += 1.0 / (k + rank)

    return sorted(
        scores,
        key=lambda doc_id: (-scores[doc_id], doc_id),
    )


class PolicyRetriever:

    def __init__(self):
        records = json.loads(
            DATA_PATH.read_text(encoding="utf-8-sig")
        )

        self.ids = [
            record["doc_id"]
            for record in records
        ]

        self.texts = {
            record["doc_id"]: record["text"]
            for record in records
        }

        self.documents = {
            doc_id: f"{doc_id}: {self.texts[doc_id]}"
            for doc_id in self.ids
        }

        assert len(self.ids) == 18
        assert len(set(self.ids)) == 18

        print("Loading sentence embedding model...")

        self.embedding_model = SentenceTransformer(
            MODEL_NAME,
            device="cpu",
        )

        self.client = chromadb.PersistentClient(
            path=str(STORE_PATH)
        )

        self.collection = self.client.get_collection(
            COLLECTION_NAME
        )

        assert self.collection.count() == 18

        tokenized_corpus = [
            tokenize(self.documents[doc_id])
            for doc_id in self.ids
        ]

        self.bm25_model = BM25Okapi(
            tokenized_corpus
        )

        print("Loading cross-encoder model...")

        self.cross_encoder = CrossEncoder(
            RERANKER_NAME,
            device="cpu",
        )

        print("All retrieval models loaded.")


    def dense(self, question, top_k=TOP_K):
        query_vector = self.embedding_model.encode(
            question,
            normalize_embeddings=True,
        )

        assert query_vector.shape == (384,)

        assert np.isclose(
            np.linalg.norm(query_vector),
            1.0,
            atol=1e-6,
            rtol=0,
        )

        results = self.collection.query(
            query_embeddings=[
                query_vector.tolist()
            ],
            n_results=min(
                top_k,
                self.collection.count(),
            ),
            include=["distances"],
        )

        return [
            {
                "doc_id": doc_id,
                "score": float(1.0 - distance),
            }
            for doc_id, distance in zip(
                results["ids"][0],
                results["distances"][0]
            )
        ]



    def bm25(self, question, top_k=TOP_K):
        scores = self.bm25_model.get_scores(
            tokenize(question)
        )

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: (
                -float(scores[i]),
                self.ids[i],
            ),
        )

        return [
            self.ids[i]
            for i in ranked_indices
            if scores[i] > 0
        ][:top_k]


    def hybrid(self, question, top_k=TOP_K):
        dense_ids = [
            result["doc_id"]
            for result in self.dense(
                question,
                TOP_K,
            )
        ]

        bm25_ids = self.bm25(
            question,
            TOP_K,
        )

        fused_ids = reciprocal_rank_fusion(
            dense_ids,
            bm25_ids,
        )

        return fused_ids[:top_k]



    def rerank(self, question, top_k=TOP_K):
        candidates = self.hybrid(
            question,
            TOP_K,
        )

        if not candidates:
            return []

        pairs = [
            (
                question,
                self.documents[doc_id],
            )
            for doc_id in candidates
        ]

        scores = np.asarray(
            self.cross_encoder.predict(
                pairs,
                show_progress_bar=False,
            )
        ).reshape(-1)

        ranked = sorted(
            zip(candidates, scores),
            key=lambda item: (
                -float(item[1]),
                item[0],
            ),
        )

        return [
            doc_id
            for doc_id, score in ranked
        ][:top_k]


    def retrieve(
        self,
        question,
        method="hybrid",
        top_k=TOP_K,
    ):
        if method == "dense":
            return [
                result["doc_id"]
                for result in self.dense(
                    question,
                    top_k,
                )
            ]

        if method == "bm25":
            return self.bm25(
                question,
                top_k,
            )

        if method == "hybrid":
            return self.hybrid(
                question,
                top_k,
            )

        if method == "rerank":
            return self.rerank(
                question,
                top_k,
            )

        raise ValueError(
            f"Unknown retrieval method: {method}"
        )