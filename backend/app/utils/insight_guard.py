"""Safety checks for text an AI model wrote. The model's output is UNTRUSTED input.
Also cleans user-controlled strings (column names, group names) before they reach a prompt."""

import json
import re
from decimal import ROUND_HALF_UP, Decimal

NUMBER_PATTERN = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
UNSAFE_PATTERN = re.compile(r"https?://|www\.|!\[|\]\(|<[a-zA-Z/!]|javascript:", re.IGNORECASE)
CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")

MAX_NARRATIVE_CHARS = 1200
MAX_SUGGESTION_CHARS = 300
MAX_SUGGESTIONS = 8
SMALL_INTEGER_LIMIT = 9   # 0-9 are treated as ordinals ("top 3"), not statistics


class InsightGuardError(Exception):
    pass


def sanitize_text(value, limit: int = 60) -> str:
    """Make a user-controlled string safe to place in a prompt or on screen."""
    text = CONTROL_CHARS.sub(" ", str(value))
    text = URL_PATTERN.sub("(link removed)", text)
    text = re.sub(r"[\[\]<>`]", "", text)       # no markdown links/images, no HTML
    return re.sub(r"\s+", " ", text).strip()[:limit]


def collect_numbers(node, found: set | None = None) -> set[float]:
    """Every number that appears anywhere in the facts, including inside strings like '13 to 29'."""
    found = set() if found is None else found
    if isinstance(node, bool):
        return found
    if isinstance(node, (int, float)):
        found.add(float(node))
    elif isinstance(node, str):
        for token in NUMBER_PATTERN.findall(node):
            found.add(float(token.replace(",", "")))
    elif isinstance(node, dict):
        for key, value in node.items():
            if key != "id":
                collect_numbers(value, found)
    elif isinstance(node, list):
        for value in node:
            collect_numbers(value, found)
    return found


def _half_up(value: float, decimals: int) -> float:
    quantum = Decimal(1).scaleb(-decimals)
    return float(Decimal(str(value)).quantize(quantum, rounding=ROUND_HALF_UP))


def unsupported_numbers(text: str, allowed: set[float]) -> list[str]:
    """Numbers in the text that match no fact (rounding to fewer decimals is allowed)."""
    bad = []
    for token in NUMBER_PATTERN.findall(text):
        clean = token.replace(",", "")
        value = float(clean)
        decimals = len(clean.split(".")[1]) if "." in clean else 0
        if decimals == 0 and value <= SMALL_INTEGER_LIMIT:
            continue
        matches = any(
            abs(value - candidate) < 1e-9
            for fact in allowed
            for candidate in (round(fact, decimals), _half_up(fact, decimals))
        )
        if not matches:
            bad.append(token.strip(","))
    return bad


def check_text(text, allowed: set[float], max_chars: int) -> str | None:
    """Return a reason to reject the text, or None if it is acceptable."""
    if not isinstance(text, str) or not text.strip():
        return "empty text"
    if len(text) > max_chars:
        return f"longer than {max_chars} characters"
    if UNSAFE_PATTERN.search(text):
        return "contains a link, markup or script"
    bad = unsupported_numbers(text, allowed)
    if bad:
        return "contains numbers that are not in the facts: " + ", ".join(bad[:3])
    return None


def parse_json_object(raw: str) -> dict:
    text = raw.strip()
    candidate = text[text.find("{"): text.rfind("}") + 1] if "{" in text else ""
    try:
        data = json.loads(candidate)
    except ValueError:
        raise InsightGuardError("The AI output was not valid JSON.")
    if not isinstance(data, dict):
        raise InsightGuardError("The AI output had the wrong shape.")
    return data


def validate_ai_output(raw: str, facts: list[dict], valid_sections) -> dict:
    """Keep only the parts of the AI answer that pass every check."""
    data = parse_json_object(raw)
    allowed = collect_numbers(facts)
    known_ids = {fact["id"] for fact in facts}
    rejected: list[str] = []

    narrative = data.get("narrative")
    problem = check_text(narrative, allowed, MAX_NARRATIVE_CHARS)
    if problem:
        rejected.append(f"narrative: {problem}")
        narrative = None

    items = data.get("suggestions") if isinstance(data.get("suggestions"), list) else []
    accepted = []
    for index, item in enumerate(items, start=1):
        label = f"suggestion {index}"
        if len(accepted) >= MAX_SUGGESTIONS:
            rejected.append(f"{label}: more than {MAX_SUGGESTIONS} suggestions")
            continue
        if not isinstance(item, dict):
            rejected.append(f"{label}: wrong shape")
            continue
        ids = item.get("fact_ids")
        if item.get("section") not in valid_sections:
            rejected.append(f"{label}: unknown section")
        elif not isinstance(ids, list) or not ids or not all(isinstance(i, str) and i in known_ids for i in ids):
            rejected.append(f"{label}: must cite fact ids that exist")
        elif (problem := check_text(item.get("text"), allowed, MAX_SUGGESTION_CHARS)):
            rejected.append(f"{label}: {problem}")
        else:
            accepted.append({"section": item["section"], "text": item["text"].strip(), "fact_ids": ids})

    return {
        "narrative": narrative.strip() if narrative else None,
        "suggestions": accepted,
        "rejected": rejected,
        "checked_items": 1 + len(items),
    }