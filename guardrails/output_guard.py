import re
from urllib.parse import urlsplit


ALLOWED_DOMAINS = {
    "support.example.com",
    "help.example.com",
}

EMAIL_PATTERN = r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"

PHONE_PATTERN = r"(?<!\d)\d{10}(?!\d)"

CARD_PATTERN = r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)"

URL_PATTERN = r"""(?:https?://|www\.)[^\s<>"']+"""


def check_output(text):
    decisions = {
        "emails_masked": 0,
        "phones_masked": 0,
        "cards_masked": 0,
        "links_removed": 0,
    }

    def filter_link(match):
        url = match.group()
        candidate = url.rstrip(".,;!?)")
        suffix = url[len(candidate):]

        if candidate.lower().startswith("www."):
            candidate = "https://" + candidate

        try:
            domain = urlsplit(candidate).hostname
        except ValueError:
            domain = None

        if domain in ALLOWED_DOMAINS:
            return url

        decisions["links_removed"] += 1
        return "[LINK REMOVED]" + suffix

    cleaned = re.sub(
        URL_PATTERN,
        filter_link,
        text,
        flags=re.IGNORECASE,
    )

    cleaned, decisions["emails_masked"] = re.subn(
        EMAIL_PATTERN,
        "[EMAIL MASKED]",
        cleaned,
    )

    cleaned, decisions["cards_masked"] = re.subn(
        CARD_PATTERN,
        "[CARD MASKED]",
        cleaned,
    )

    cleaned, decisions["phones_masked"] = re.subn(
        PHONE_PATTERN,
        "[PHONE MASKED]",
        cleaned,
    )

    return {
        "answer": cleaned,
        "modified": cleaned != text,
        **decisions,
    }