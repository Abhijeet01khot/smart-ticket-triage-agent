import os
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest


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
        self.app.button[0].click().run()
        self.assertTrue(self.app.error)
        self.click("Evaluation")
        self.assertEqual(len(self.app.metric), 3)
        self.assertEqual(self.app.session_state.store.summaries(), [])
