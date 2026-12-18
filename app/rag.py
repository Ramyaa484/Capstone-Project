import json
from pathlib import Path
from functools import lru_cache

from app.retrieval import PolicyRetriever


ROOT = Path(__file__).resolve().parents[1]

PROMPT_PATH = ROOT / "prompts" / "rag_answer.txt"
POLICY_PATH = ROOT / "data" / "help_center.json"
THRESHOLD_PATH = ROOT / "models" / "rag_threshold.json"

REFUSAL_TEXT = (
    "I don't have information about that. "
    "Please contact support."
)

DEFAULT_THRESHOLD = 0.35
RETRIEVAL_METHOD = "rerank"
CONTEXT_TOP_K = 3


@lru_cache(maxsize=1)
def get_retriever():
    return PolicyRetriever()


@lru_cache(maxsize=1)
def load_policies():
    records = json.loads(
        POLICY_PATH.read_text(encoding="utf-8-sig")
    )

    return {
        record["doc_id"]: record["text"]
        for record in records
    }



def load_threshold():
    if THRESHOLD_PATH.exists():
        config = json.loads(
            THRESHOLD_PATH.read_text(
             encoding="utf-8-sig"   
            )
        )
        return float(config["threshold"])

    return DEFAULT_THRESHOLD


def build_prompt(question, doc_ids):
    policies = load_policies()

    context = "\n\n".join(
        f"{doc_id}: {policies[doc_id]}"
        for doc_id in doc_ids
    )

    template = PROMPT_PATH.read_text(
        encoding="utf-8-sig"
    )

    return template.format(
        context=context,
        question=question,
    )



def deterministic_generate(rendered_prompt):
    context = rendered_prompt.split(
        "\nContext:\n", 1
    )[1].split(
        "\nQuestion:\n", 1
    )[0].strip()

    if not context:
        return REFUSAL_TEXT

    first_document = context.split(
        "\n\n", 1
    )[0]

    doc_id, text = first_document.split(
        ": ", 1
    )

    return f"{text} [{doc_id}]"



def top_dense_similarity(question):
    retriever = get_retriever()

    results = retriever.dense(
        question,
        top_k=1,
    )

    if not results:
        return -1.0

    return float(results[0]["score"])


def answer(question, threshold=None):
    if threshold is None:
        threshold = load_threshold()

    similarity = top_dense_similarity(question)

    if similarity < threshold:
        return {
            "answer": REFUSAL_TEXT,
            "refused": True,
            "sources": [],
            "similarity": similarity,
            "threshold": threshold,
            "threshold_passed": False,
        }

    retriever = get_retriever()

    doc_ids = retriever.retrieve(
        question,
        method=RETRIEVAL_METHOD,
        top_k=CONTEXT_TOP_K,
    )

    if not doc_ids:
        return {
            "answer": REFUSAL_TEXT,
            "refused": True,
            "sources": [],
            "similarity": similarity,
            "threshold": threshold,
            "threshold_passed": True,
        }

    rendered_prompt = build_prompt(
        question,
        doc_ids,
    )

    generated_answer = deterministic_generate(
        rendered_prompt
    )

    refused = generated_answer == REFUSAL_TEXT

    return {
        "answer": generated_answer,
        "refused": refused,
        "sources": [] if refused else [
            doc_id for doc_id in doc_ids
            if doc_id in generated_answer
        ],
        "similarity": similarity,
        "threshold": threshold,
        "threshold_passed": True,
    }