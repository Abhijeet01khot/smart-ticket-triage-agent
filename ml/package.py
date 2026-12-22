"""Regenerate the hosted classifiers from verified public inputs and bundled scenarios."""
import gzip
import json

from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from .data import CATEGORIES, PRIORITIES, prepare
from .portable import DIRECTORY, PortableSVM
from .train import fit


def pack(pipeline):
    classifier = pipeline["model"]
    if not isinstance(classifier, LinearSVC):
        raise ValueError("The portable format requires a linear SVM")
    result = {"labels": classifier.classes_.tolist(), "bias": classifier.intercept_.tolist()}
    offset = 0
    for name, vectorizer in pipeline["tfidf"].transformer_list:
        terms = vectorizer.get_feature_names_out()
        idfs = vectorizer.idf_
        result[name] = {
            term: [round(float(idfs[i]), 8), *classifier.coef_[:, offset + i].round(8).tolist()]
            for i, term in enumerate(terms)
        }
        offset += len(terms)
    return result


def main():
    # Deliberately avoid local review sheets and locally retrained joblib files.
    rows, _ = prepare()
    if any(r.source not in {"banking77", "bitext", "scenario"} for r in rows if r.split == "train"):
        raise ValueError("Unexpected source for hosted training")
    messages = [r.text for r in rows]
    bundles = {}
    with threadpool_limits(limits=1):
        for target, labels in (("category", CATEGORIES), ("priority", PRIORITIES)):
            pipeline, _ = fit(rows, target, labels)
            packed = pack(pipeline)
            portable = PortableSVM(packed)
            if portable.predict(messages) != pipeline.predict(messages).tolist():
                raise ValueError(f"Prediction mismatch for {target}")
            data = json.dumps(packed, separators=(",", ":"), allow_nan=False).encode()
            bundles[target] = gzip.compress(data, compresslevel=9, mtime=0)
            print(f"{target} matched all {len(messages)} messages")
    DIRECTORY.mkdir(exist_ok=True)
    for target, payload in bundles.items():
        (DIRECTORY / f"{target}.json.gz").write_bytes(payload)


if __name__ == "__main__":
    main()
