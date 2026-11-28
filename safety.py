import re
from typing import Optional

# Layer 1: High-confidence offline/local pattern gate
CRISIS_PATTERNS = [
    r"\b(kill|end)\s+(myself|my\s+life)\b",
    r"\bsuicid(e|al)\b",
    r"\bwant\s+to\s+die\b",
    r"\bhurt\s+myself\b",
    r"\bself[- ]?harm\b",
    r"\bno\s+reason\s+to\s+live\b",
    r"\bbetter\s+off\s+dead\b",
]

COMPILED_PATTERNS = [re.compile(p, re.IGNORECASE) for p in CRISIS_PATTERNS]

CRISIS_RESPONSE = {
    "is_crisis": True,
    "reply": (
        "I'm worried about what you just wrote. Please talk to someone who can help right now. "
        "These lines are free and confidential:"
    ),
    "resources": [
        {"name": "Tele-MANAS (India, 24/7 Toll-Free)", "contact": "14416 / 1-800-891-4416"},
        {"name": "Aasra (India)", "contact": "+91-9820466726"},
        {"name": "International Helplines", "contact": "https://findahelpline.com"},
    ],
}

def check_crisis_layer1(text: str) -> bool:
    return any(pattern.search(text) for pattern in COMPILED_PATTERNS)

async def check_crisis_layer2(text: str) -> bool:
    """
    Hook for a lightweight safety classifier (e.g., DistilBERT or moderation API)
    to catch indirect crisis language that regex misses.
    """
    # TODO: plug in a small classifier or moderation endpoint here
    return False

async def run_safety_gate(text: str) -> Optional[dict]:
    if check_crisis_layer1(text) or await check_crisis_layer2(text):
        return CRISIS_RESPONSE
    return None