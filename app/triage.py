import json
import re
from pathlib import Path


LABELS = (
    "refund",
    "delivery_delay",
    "wrong_item",
    "food_quality",
    "payment_failure",
    "account",
)


KEYWORDS = {
    "refund": [
        "refund", "reimbursement", "money back",
        "cancelled order"
    ],
    "delivery_delay": [
        "waiting", "late", "delay", "after an hour",
        "not reached", "time keeps increasing"
    ],
    "wrong_item": [
        "wrong", "missing", "different dish",
        "someone else's food"
    ],
    "food_quality": [
        "cold", "stale", "smelled", "bad",
        "soggy", "undercooked", "spoiled"
    ],
    "payment_failure": [
        "payment", "deducted", "upi",
        "wallet", "transaction"
    ],
    "account": [
        "account", "log in", "login",
        "opt", "saved address", "password"
    ],
}


def load_prompt(name):
    return Path("prompts", name).read_text(
        encoding="utf-8-sig"
    )



def tokenize(text):
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def deterministic_generate(rendered_prompt):
    text = rendered_prompt.rsplit(
        "\nTicket:", 1
    )[-1].strip().lower()

    scores = {
        label: float(sum(
            keyword in text
            for keyword in KEYWORDS[label]
        ))
        for label in LABELS
    }

    examples = re.findall(
        r"^Input: (.+)\nOutput: (.+)$",
        rendered_prompt,
        flags=re.MULTILINE,
    )

    ticket_tokens = tokenize(text)

    for example_text, example_output in examples:
        try:
            label = json.loads(
                example_output
            )["category"]
        except (ValueError, KeyError, TypeError):
            continue

        if label not in LABELS:
            continue

        example_tokens = tokenize(example_text)
        union = ticket_tokens | example_tokens

        similarity = (
            len(ticket_tokens & example_tokens)
            / len(union)
            if union else 0.0
        )

        scores[label] += similarity

    if max(scores.values()) == 0:
        return json.dumps({"category": "unknown"})

    label = max(LABELS, key=lambda x: scores[x])

    return json.dumps({"category": label})



def parse_category(raw_output):
    try:
        result = json.loads(raw_output)

        if not isinstance(result, dict):
            return None

        if set(result) != {"category"}:
            return None

        category = result["category"]

        if category not in LABELS:
            return None

        return category

    except (ValueError, TypeError, KeyError):
        return None


def classify_ticket(text, prompt):
    rendered_prompt = prompt.replace("{text}", text)

    raw_output = deterministic_generate(
        rendered_prompt
    )

    return parse_category(raw_output)