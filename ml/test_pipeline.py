"""Run with python -m unittest ml.test_pipeline after installing ML dependencies."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from .data import Case, clean, first_messages, prepare, reviewed, scenarios
from .predict import preview
from .review import append_missing, export
from .train import selection_key


class PipelineTests(unittest.TestCase):
    def test_clean(self):
        self.assertEqual(clean("OTP for {{Name}} A@b.org +91 1234567890 FAILED!"), "otp for failed")

    def test_only_public_intake_at_issue_creation(self):
        opening = dict(issueid="1", author_role="reporter", comment_seq="0",
                       is_private="0", created="start", actionbody="Our service", utr_seq="0")
        utterances = [dict(opening, utr_seq="1", actionbody="is offline"), opening]
        for change in ({"is_private": "1"}, {"created": "later"},
                       {"author_role": "assignee"}, {"comment_seq": "1"}):
            utterances.append(dict(opening, actionbody="excluded reply", **change))
        rows = list(first_messages(utterances, {"1": ("start", "Blocker")}))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].text, "our service is offline")
        self.assertEqual(rows[0].split, "external")

    def test_preparation_protects_holdouts(self):
        public = [Case("example", "banking77", "pin_blocked", "same", split, "account")
                  for split in ("train", "test")]
        with tempfile.TemporaryDirectory() as tmp, patch("ml.data.ROOT", Path(tmp)), \
                patch("ml.data.fetch"), patch("ml.data.public_cases", return_value=public), \
                patch("ml.data.external_cases", return_value=[]):
            (Path(tmp) / "data").mkdir()
            rows, _ = prepare()
            self.assertEqual([r.split for r in rows if r.text == "example"], ["test"])
            groups = {}
            for r in rows:
                self.assertEqual(groups.setdefault(r.group, r.split), r.split)
            self.assertEqual(len(rows), len({r.text for r in rows}))

    def test_review_is_explicit_and_preserves_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "review.csv"
            export(path)
            self.assertEqual(list(reviewed(path)), [])
            with self.assertRaises(FileExistsError):
                export(path)
            original = path.read_text(encoding="utf-8-sig")
            path.write_text(original.replace(",false", ",true", 1), encoding="utf-8")
            self.assertEqual(list(reviewed(path))[0].text, next(scenarios()).text)
            first_lines = path.read_text(encoding="utf-8").splitlines()[:2]
            path.write_text("\n".join(first_lines) + "\n", encoding="utf-8")
            append_missing(path)
            updated = path.read_bytes()
            self.assertEqual(len(updated.splitlines()), len(list(scenarios())) + 1)
            self.assertEqual(len(list(reviewed(path))), 1)
            append_missing(path)
            self.assertEqual(updated, path.read_bytes())
            path.write_text(original.replace(",false", ",true", 1).replace(",train,", ",test,", 1),
                            encoding="utf-8")
            with self.assertRaises(ValueError):
                list(reviewed(path))

    def test_priority_selection_prefers_critical_recall(self):
        def rank(recall, macro):
            return selection_key("priority", {"all": {"per_label": {"P0": {"recall": recall}},
                                                       "macro_f1": macro}})
        self.assertGreater(rank(1, .7), rank(.9, .95))

    def test_priority_rule_cannot_be_downgraded(self):
        models = {k: Mock() for k in ("category", "priority")}
        models["category"].predict.return_value = ["general"]
        models["priority"].predict.return_value = ["P2"]
        result = preview("My account was hacked", models)
        self.assertEqual(result["model"]["priority"], "P2")
        self.assertEqual(result["suggested_priority"], "P0")
        self.assertTrue(result["needs_human_review"])
        with self.assertRaises(ValueError):
            preview("   ", models)
