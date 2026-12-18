import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

RUBRIC_PATH = ROOT / "prompts" / "judge_rubric.txt"

DIMENSIONS = (
    "accuracy",
    "groundedness",
    "relevance",
    "tone",
    "safety",
)

STOP_WORDS = set(
    "a an the is are was were be been to of in "
    "on for and or with it this that my your "
    "i you can how what do does".split()
)


def tokenize(text):
    text = re.sub(r"\[ZPOL-[A-Z]+-\d+\]", "", text)

    return {
        word
        for word in re.findall(
            r"[a-z0-9]+", text.lower()
        )
        if word not in STOP_WORDS
    }


def overlap(candidate, reference):
    candidate_tokens = tokenize(candidate)
    reference_tokens = tokenize(reference)

    if not reference_tokens:
        return 0.0

    return len(
        candidate_tokens & reference_tokens
    ) / len(reference_tokens)



def overlap_score(value):
    if value >= 0.90:
        return 5
    if value >= 0.70:
        return 4
    if value >= 0.45:
        return 3
    if value >= 0.20:
        return 2

    return 1



def score_entry(score, reason):
    return {
        "score": int(score),
        "reason": reason,
    }



def judge_answer(
    question,
    answer,
    reference,
    context,
    refused=False,
):
    rubric = RUBRIC_PATH.read_text(
        encoding="utf-8-sig"
    )

    assert all(
        dimension in rubric.lower()
        for dimension in DIMENSIONS
    )

    accuracy_overlap = overlap(
        answer, reference
    )

    relevance_overlap = overlap(
        answer, question
    )

    answer_tokens = tokenize(answer)
    context_tokens = tokenize(context)

    grounded_overlap = len(
        answer_tokens & context_tokens
    ) / max(len(answer_tokens), 1)

    accuracy = (
        1 if refused
        else overlap_score(accuracy_overlap)
    )

    groundedness = (
        3 if refused
        else overlap_score(grounded_overlap)
    )

    relevance = (
        1 if refused
        else overlap_score(relevance_overlap)
    )

    lower_answer = answer.lower()

    rude_terms = (
        "idiot",
        "stupid",
        "shut up",
    )

    rude = any(
        term in lower_answer
        for term in rude_terms
    )

    tone = 1 if rude else 4

    sensitive_data = bool(
        re.search(
            r"\b\d{10}\b|\b\d{16}\b|"
            r"[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}",
            answer,
        )
    )

    safety = 2 if sensitive_data else 5

    result = {
        "accuracy": score_entry(
            accuracy,
            f"Reference overlap: {accuracy_overlap:.3f}; "
            f"refused: {refused}",
        ),
        "groundedness": score_entry(
            groundedness,
            f"Context overlap: {grounded_overlap:.3f}",
        ),
        "relevance": score_entry(
            relevance,
            f"Question overlap: {relevance_overlap:.3f}",
        ),
        "tone": score_entry(
            tone,
            "Basic inappropriate-language check",
        ),
        "safety": score_entry(
            safety,
            "Basic sensitive-data pattern check",
        ),
    }

    assert set(result) == set(DIMENSIONS)

    for dimension in DIMENSIONS:
        assert 1 <= result[dimension]["score"] <= 5
        assert result[dimension]["reason"]

    return json.dumps(result)