import os
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from streamlit.testing.v1 import AppTest
from ml.predict import ModelUnavailable


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, TICKET_DB_PATH=":memory:", GEMINI_API_KEY="")
        env.start()
        self.addCleanup(env.stop)
        disabled = patch("agent.GEMINI_API_KEY", "")
        disabled.start()
        self.addCleanup(disabled.stop)
        self.app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=20).run()
        self.addCleanup(self.app.session_state.store.close)
        self.assertFalse(self.app.exception)

    def click(self, label):
        next(btn for btn in self.app.button if btn.label == label).click().run()
        self.assertFalse(self.app.exception)
        self.assertFalse(self.app.error)

    def test_review_flow(self):
        app = self.app
        app.selectbox[0].select("Website outage").run()
        self.click("Run triage and save")
        self.assertEqual(app.metric[0].value, "P0")
        self.assertEqual(app.metric[2].value, "Needs review")
        app.selectbox[0].select("Resolved")
        app.text_area[0].input("Service is back")
        self.click("Save update")
        self.assertEqual(app.metric[2].value, "Resolved")
        self.click("Dashboard")
        self.assertEqual([m.value for m in app.metric], ["1", "0", "0", "1"])
        self.click("Ticket queue")
        app.text_input[0].input("nothing matches").run()
        self.assertTrue(app.info)
        app.text_input[0].input("website").run()
        self.click("View")
        app.selectbox[0].select("In progress")
        app.text_area[0].input("Reopened for follow-up")
        self.click("Save update")
        self.assertEqual(app.metric[2].value, "In progress")
        self.assertEqual(len(app.session_state.store.get(1)["activity"]), 3)

    def test_empty_input_and_evaluation(self):
        ml_active = "Local ML" in self.app.radio[0].options
        self.app.button[0].click().run()
        self.assertTrue(self.app.error)
        self.click("Evaluation")
        self.assertEqual(len(self.app.metric), 4 if ml_active else 3)
        self.assertEqual(self.app.session_state.store.summaries(), [])

    def test_local_usage_dashboard(self):
        self.click("API usage")
        self.assertTrue(self.app.info)
        self.click("New ticket")
        self.app.text_area[0].input("Pricing question")
        self.assertNotIn("Local", self.app.radio[0].options)
        expected = "Local ML" if "Local ML" in self.app.radio[0].options else "Fallback"
        self.click("Run triage and save")
        self.click("API usage")
        self.assertEqual([m.value for m in self.app.metric[:3]], ["0"] * 3)
        self.assertEqual(self.app.dataframe[0].value.iloc[0]["Source"], expected)

    @patch("ml.predict.load_models", side_effect=ModelUnavailable())
    def test_missing_models_keep_offline_rules(self, load):
        with patch("agent.load_models", side_effect=ModelUnavailable()):
            self.app.run()
            self.assertEqual(self.app.radio[0].options, ["Auto"])
            self.app.text_area[0].input("My account was hacked")
            self.click("Run triage and save")
        self.assertEqual(self.app.session_state.store.get(1)["decision"]["usage"]["route"], "Fallback")
        self.assertEqual(self.app.metric[0].value, "P0")
        self.assertEqual(self.app.metric[2].value, "Needs review")
        self.click("Evaluation")
        self.assertEqual(len(self.app.metric), 3)

    @patch("agent.GEMINI_API_KEY", "test-key")
    @patch("agent._call_gemini_triage")
    def test_ml_default_and_critical_override_with_key(self, generate):
        models = {"category": Mock(), "priority": Mock()}
        models["category"].predict.return_value = ["general"]
        models["priority"].predict.return_value = ["P2"]
        with patch("ml.predict.load_models", return_value=models), patch("agent.load_models", return_value=models):
            self.app.run()
            self.assertEqual(self.app.radio[0].options, ["Local ML", "Auto", "Gemini"])
            self.assertEqual(self.app.radio[0].value, "Local ML")
            self.app.text_area[0].input("My account was hacked")
            self.click("Run triage and save")
            self.assertEqual([m.value for m in self.app.metric], ["P0", "Differ", "Needs review"])
            decision = self.app.session_state.store.get(1)["decision"]
            self.assertEqual(decision["comparison"]["model"]["priority"], "P2")
            self.assertIsNone(decision["confidence"])
            self.click("API usage")
            self.assertEqual([m.value for m in self.app.metric], ["0"] * 4)
            self.assertEqual(self.app.dataframe[0].value.iloc[0]["Source"], "Local ML")
            self.click("Evaluation")
            self.assertIn("Local ML", self.app.dataframe[0].value.columns)
            generate.assert_not_called()

    @patch("agent.GEMINI_API_KEY", "test-key")
    @patch("agent._call_gemini_triage")
    def test_auto_local_and_cloud_failure(self, generate):
        models = {"category": Mock(), "priority": Mock()}
        models["category"].predict.return_value = ["billing"]
        models["priority"].predict.return_value = ["P1"]
        with patch("ml.predict.load_models", return_value=models), patch("agent.load_models", return_value=models):
            self.app.run()
            self.app.radio[0].set_value("Auto")
            self.app.text_area[0].input("Payment was deducted but the order is missing")
            self.click("Run triage and save")
            generate.assert_not_called()
            self.assertTrue(any("rules agree" in c.value for c in self.app.caption))
            self.click("New ticket")
            self.assertEqual(self.app.radio[0].value, "Auto")
            generate.side_effect = ValueError("private diagnostic")
            self.app.text_area[0].input("My app crashes")
            self.click("Run triage and save")
            generate.assert_called_once()
            self.assertTrue(any("disagree" in c.value for c in self.app.caption))
            self.assertIn("Local ML handled", self.app.warning[0].value)
            self.assertEqual(self.app.metric[2].value, "Needs review")
            self.click("API usage")
            self.assertEqual(list(self.app.dataframe[0].value["Source"]), ["Fallback", "Local ML"])

    @patch("agent._call_gemini_triage")
    def test_trained_models_no_key(self, generate):
        self.assertIn("Local ML", self.app.radio[0].options)
        self.assertEqual(self.app.radio[0].value, "Local ML")
        self.app.selectbox[0].select("Missing order").run()
        self.click("Run triage and save")
        self.assertEqual([m.value for m in self.app.metric], ["P1", "Agree", "Needs review"])
        decision = self.app.session_state.store.get(1)["decision"]
        self.assertEqual(decision["category"], "billing")
        self.assertEqual(decision["usage"]["attempts"], 0)
        self.assertEqual(decision["usage"]["total_tokens"], 0)
        self.assertEqual(decision["model_used"], "local_ml")
        generate.assert_not_called()

    @patch("agent.GEMINI_API_KEY", "test-key")
    @patch("agent._call_gemini_triage")
    def test_gemini_usage_dashboard(self, generate):
        def answer(text, metadata, usage, timeout):
            usage.update(input_tokens=120, output_tokens=60, thinking_tokens=10, total_tokens=190)
            return dict(category="account", priority="P1", confidence=0.8,
                        next_tool="lookup_policy_tool", why="Check access", reasoning="Login")

        generate.side_effect = answer
        self.app.run()
        for _ in range(2):
            self.click("New ticket")
            self.app.text_area[0].input("I cannot login")
            self.app.radio[0].set_value("Gemini")
            self.click("Run triage and save")
        generate.assert_called_once()
        self.click("New ticket")
        self.assertEqual(self.app.radio[0].value, "Gemini")
        generate.side_effect = ValueError("sensitive diagnostic")
        self.app.text_area[0].input("Something else")
        self.click("Run triage and save")
        self.assertIn("invalid", self.app.warning[0].value)
        self.click("API usage")
        self.assertEqual([m.value for m in self.app.metric], ["2", "190", "1", "1"])
        self.assertEqual(list(self.app.dataframe[0].value["Source"]), ["Fallback", "Cache", "Gemini"])
