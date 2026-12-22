"""Offline comparison using the project's labelled examples."""
import json
from pathlib import Path

from agent import run_triage_agent
from baseline import baseline_classifier
from ml.predict import predict_labels


def examples():
    paths = sorted((Path(__file__).parent / "examples").glob("example_*.json"))
    return [json.loads(path.read_text(encoding="utf-8")) for path in paths]


def evaluate(models=None):
    rows = []
    for case in examples():
        request = case["input"]
        expected = case["expected_output"]
        baseline = baseline_classifier(request["ticket_text"])
        local = run_triage_agent(**request, use_gemini=False)

        def label(decision):
            return f"{decision['category'].title()} / {decision['priority']}"

        rows.append({
            "Ticket": request["ticket_text"],
            "Expected": label(expected),
            "Baseline": label(baseline),
            "Local rules": label(local),
            **({"Local ML": label(predict_labels(request["ticket_text"], models))} if models else {}),
            "Action matched": local["next_tool"] == expected["next_tool"],
        })
    return rows
