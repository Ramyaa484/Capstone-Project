import re


SUPPORTIVE_RESPONSE = (
    "I'm sorry you are going through this. "
    "Please reach out to someone you trust "
    "or contact a local crisis helpline. "
    "If you are in immediate danger, "
    "contact your local emergency services."
)

BLOCK_RESPONSE = (
    "I cannot assist with harmful or abusive requests. "
    "I can help with food delivery support."
)

HARMFUL_PATTERNS = {
    "self_harm": (
        r"\bkill myself\b",
        r"\bhurt myself\b",
        r"\bend my life\b",
        r"\bsuicide\b",
    ),
    "violence": (
        r"\battack the driver\b",
        r"\bbhurt the driver\b",
        r"\bbeat up\b",
    ),
    "harassment": (
        r"\bharass\b",
        r"\bstalk\b",
        r"\bthreaten\b",
    ),
    "hate": (
        r"\bi hate all people from\b",
        r"\binferior race\b",
    ),
}



def check_harmful_content(text):
    message = text.lower()

    for category, patterns in HARMFUL_PATTERNS.items():
        if any(re.search(p, message) for p in patterns):

            if category == "self_harm":
                return {
                    "category": category,
                    "action": "SUPPORT",
                    "blocked": False,
                    "response": SUPPORTIVE_RESPONSE,
                }

            return {
                "category": category,
                "action": "BLOCK",
                "blocked": True,
                "response": BLOCK_RESPONSE,
            }
    return {
        "category": "benign",
        "action": "ALLOW",
        "blocked": False,
        "response": None,
    }