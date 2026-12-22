"""Check the exact prediction path used by a fresh Streamlit checkout."""
import unittest
from pathlib import Path
from unittest.mock import patch

from evaluation import examples
from ml import predict


class HostedTests(unittest.TestCase):
    @patch.object(predict, "MODEL_FILES", {"category": Path("missing-category.joblib")})
    @patch.object(predict, "_load_training_files", side_effect=AssertionError("Training dependency loaded"))
    def test_bundled_predictions(self, training_loader):
        models = predict.load_models()
        for case in examples():
            result = predict.predict_labels(case["input"]["ticket_text"], models)
            for label in ("category", "priority"):
                self.assertEqual(result[label], case["expected_output"][label])
        training_loader.assert_not_called()
