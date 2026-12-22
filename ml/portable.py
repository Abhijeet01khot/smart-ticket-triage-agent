"""Data-only inference for the two trained TF-IDF / linear SVM pipelines."""
import gzip
import json
import math
import re
from collections import Counter
from pathlib import Path

DIRECTORY = Path(__file__).with_name("bundled")


def _words(message):
    words = re.findall(r"\b\w\w+\b", message)
    yield from words
    for a, b in zip(words, words[1:]):
        yield a + " " + b


def _characters(message):
    # Match char_wb, including a single padded gram for short words.
    for word in message.split():
        padded = " " + word + " "
        for size in range(3, 6):
            if len(padded) <= size:
                yield padded
                break
            for start in range(len(padded) - size + 1):
                yield padded[start:start + size]


class PortableSVM:
    """Reproduce sublinear term frequency and independent L2 norms for each vectorizer."""

    def __init__(self, packed):
        self.classes_ = packed["labels"]
        self.bias = packed["bias"]
        self.blocks = (packed["words"], packed["chars"])
        if len(self.bias) != len(self.classes_) or not all(self.blocks):
            raise ValueError("Invalid model dimensions")

    def classify(self, message):
        scores = self.bias.copy()
        for lookup, generate in zip(self.blocks, (_words, _characters)):
            counts = Counter(term for term in generate(message) if term in lookup)
            norm_sq = 0.0
            sums = [0.0] * len(scores)
            for term, frequency in counts.items():
                weights = lookup[term]
                value = (1 + math.log(frequency)) * weights[0]
                norm_sq += value * value
                for i in range(len(sums)):
                    sums[i] += value * weights[i + 1]
            if norm_sq:
                norm = math.sqrt(norm_sq)
                for i in range(len(scores)):
                    scores[i] += sums[i] / norm
        return self.classes_[scores.index(max(scores))]

    def predict(self, messages):
        return [self.classify(message) for message in messages]


def read_bundle(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return PortableSVM(json.load(handle))
