"""Train two local text classifiers and save reproducible offline evaluations."""
import argparse
import json
import platform
from collections import Counter
from pathlib import Path

import joblib
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from .data import CATEGORIES, PRIORITIES, prepare
from .fetch import ROOT

MODELS = ROOT / "models"
REPORTS = ROOT / "reports/local"


def features():
    return FeatureUnion([
        ("words", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
        ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
    ])


def score(y, predictions, labels):
    stats = classification_report(y, predictions, labels=labels, output_dict=True, zero_division=0)
    return {
        "size": len(y), "accuracy": accuracy_score(y, predictions),
        "macro_f1": stats["macro avg"]["f1-score"],
        "weighted_f1": stats["weighted avg"]["f1-score"],
        "per_label": {label: stats[label] for label in labels},
        "confusion": confusion_matrix(y, predictions, labels=labels).tolist(),
    }


def evaluate(rows, target, labels, predictions):
    actual = [getattr(row, target) for row in rows]
    results = {"all": score(actual, predictions, labels)}
    for source in sorted({r.source for r in rows}):
        indices = [i for i, row in enumerate(rows) if row.source == source]
        results[source] = score([actual[i] for i in indices], predictions[indices], labels)
    return results


def selection_key(target, validation):
    overall = validation["all"]
    if target == "priority":
        return overall["per_label"]["P0"]["recall"], overall["macro_f1"]
    scores = [s["macro_f1"] for k, s in validation.items() if k != "all"]
    return sum(scores) / len(scores), overall["macro_f1"]


def fit(rows, target, labels):
    def subset(split):
        return [r for r in rows if r.split == split and getattr(r, target)]

    train, validation = subset("train"), subset("validation")
    vectorizer = features()
    x = vectorizer.fit_transform([r.text for r in train])
    y = [getattr(r, target) for r in train]
    valid_x = vectorizer.transform([r.text for r in validation])
    candidates = {
        "Logistic regression": LogisticRegression(class_weight="balanced", C=4, max_iter=500),
        "Linear SVM": LinearSVC(class_weight="balanced", random_state=42),
        "Multinomial NB": MultinomialNB(alpha=0.1, fit_prior=False),
    }
    scores = {}
    for name, model in candidates.items():
        model.fit(x, y)
        scores[name] = evaluate(validation, target, labels, model.predict(valid_x))
    winner = max(scores, key=lambda name: selection_key(target, scores[name]))
    pipeline = Pipeline([("tfidf", vectorizer), ("model", candidates[winner])])
    result = {
        "labels": labels, "train_counts": dict(Counter(y)), "validation": scores,
        "winner": winner,
    }
    for split in ("test", "external"):
        cases = subset(split)
        if cases:
            result[split] = evaluate(cases, target, labels, pipeline.predict([r.text for r in cases]))
    return pipeline, result


def markdown(report):
    lines = [
        "# Local triage experiment", "",
        "Priority labels are provisional. Human review remains necessary. "
        "Only message text enters the classifiers.", "",
        "| Source | Train | Validation | Test | External |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, splits in report["sources"].items():
        lines.append(f"| {name} | " + " | ".join(str(splits.get(s, 0))
                     for s in ("train", "validation", "test", "external")) + " |")
    lines += ["", "BANKING77 and Bitext supply mapped categories only. Each synthetic scenario has "
              "two related messages. Helpdesk priorities use an approximate mapping for a separate "
              "stress test and never enter model selection.", ""]
    for target in ("category", "priority"):
        task = report[target]
        lines += [f"## {target.title()} — {task['winner']}", "",
                  "Category selection gives each validation source equal weight in macro F1."
                  if target == "category" else "Priority selection maximizes P0 recall, breaking ties with macro F1.",
                  "", "| Evaluation | Messages | Accuracy | Macro F1 | Weighted F1 | P0 found |",
                  "|---|---:|---:|---:|---:|---:|"]

        def show(name, metrics):
            p0 = "—"
            if target == "priority":
                p0 = f"{metrics['confusion'][0][0]} / {sum(metrics['confusion'][0])}"
            lines.append(f"| {name} | {metrics['size']} | {metrics['accuracy']:.1%} | "
                         f"{metrics['macro_f1']:.3f} | {metrics['weighted_f1']:.3f} | {p0} |")

        for model, metrics in task["validation"].items():
            show(f"Validation · {model}", metrics["all"])
            if target == "category":
                for name, source in metrics.items():
                    if name != "all":
                        show(f"↳ {name}", source)
        for name, metrics in task["test"].items():
            show(f"Test · {name}", metrics)
        if "external" in task:
            show("External · helpdesk proxy", task["external"]["all"])
        lines += [""]
        for split in ("test", "external"):
            if split not in task:
                continue
            metrics = task[split]["all"]
            lines += [f"### {split.title()} by true label", "",
                      "| Label | Precision | Recall | F1 | Count |",
                      "|---|---:|---:|---:|---:|"]
            for label, m in metrics["per_label"].items():
                lines.append(f"| {label} | {m['precision']:.3f} | {m['recall']:.3f} | "
                             f"{m['f1-score']:.3f} | {int(m['support'])} |")
            lines += ["", "Confusion matrix with predicted labels across columns", "",
                      "| Actual | " + " | ".join(task["labels"]) + " |",
                      "|---|" + "---:|" * len(task["labels"])]
            for label, row in zip(task["labels"], metrics["confusion"]):
                lines.append(f"| {label} | " + " | ".join(map(str, row)) + " |")
            lines += [""]
    lines += ["See [metrics.json](metrics.json) for per-source results, training counts and input audit.",
              "Scores measure raw model predictions before rule overrides. "
              "Banking queries dominate the category test. The synthetic holdout is small and "
              "related messages are correlated. Neither benchmark establishes production accuracy.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reviews", type=Path, help="Optional CSV of manually reviewed cases")
    rows, audit = prepare(parser.parse_args().reviews)
    report = {"python": platform.python_version(), "sklearn": sklearn.__version__, "audit": audit,
              "sources": {src: dict(Counter(r.split for r in rows if r.source == src))
                          for src in sorted({r.source for r in rows})}}
    models = {}
    with threadpool_limits(limits=1):
        for target, labels in (("category", CATEGORIES), ("priority", PRIORITIES)):
            models[target], report[target] = fit(rows, target, labels)
    MODELS.mkdir(exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    for target, model in models.items():
        joblib.dump(model, MODELS / f"{target}.joblib", compress=3)
    (REPORTS / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (REPORTS / "results.md").write_text(markdown(report), encoding="utf-8")
    print(f"Saved models to {MODELS} and results to {REPORTS}")


if __name__ == "__main__":
    main()
