"""Conservative nearest-neighbour classifier fitted to workspace approvals."""
import re
from collections import Counter
from math import sqrt


def features(text):
    tokens = re.findall(r"\w+", text.casefold())
    return Counter(tokens + [a + " " + b for a, b in zip(tokens, tokens[1:])])


def nearest(text, approved):
    query = features(text)
    size = sum(n*n for n in query.values())
    if not size:
        return None
    matches = []
    for row in approved:
        vector = features(row["message"])
        if not vector:
            continue
        score = sum(n * query[t] for t, n in vector.items()) / sqrt(size * sum(n*n for n in vector.values()))
        if score >= 0.9:
            matches.append((score, row))
    if not matches or len({(row["category"], row["priority"]) for _, row in matches}) > 1:
        return None
    score, row = max(matches, key=lambda item: item[0])
    return {"ticket_id": row["id"], "similarity": round(score, 3),
            "category": row["category"], "priority": row["priority"]}
