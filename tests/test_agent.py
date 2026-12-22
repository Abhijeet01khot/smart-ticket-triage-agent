import json
import unittest
from pathlib import Path
from unittest.mock import patch

import agent


class TriageTests(unittest.TestCase):
    def test_bundled_examples_without_network(self):
        files = sorted((Path(__file__).parents[1] / "examples").glob("example_*.json"))
        self.assertGreaterEqual(len(files), 10)
        for path in files:
            with self.subTest(case=path.name):
                case = json.loads(path.read_text(encoding="utf-8"))
                result = agent.run_triage_agent(**case["input"], use_gemini=False)
                for field in ("category", "priority", "next_tool"):
                    self.assertEqual(result[field], case["expected_output"][field])

    def test_priority_and_word_boundaries(self):
        for message, priority in [
            ("All users are unable to access the website", "P0"),
            ("My account was hacked and my card charged", "P0"),
            ("I cannot login to change my phone number", "P1"),
            ("Where can I download the pricing guide?", "P2"),
            ("The template looks good", "P2"),
        ]:
            with self.subTest(message=message):
                result = agent.run_triage_agent(message, use_gemini=False)
                self.assertEqual(result["priority"], priority)

    def test_uncertain_cases_and_critical_cases_are_flagged(self):
        for message in ("I need some help", "Complete outage"):
            result = agent.run_triage_agent(message, use_gemini=False)
            self.assertEqual(result["next_tool"], "human_escalation_tool")
            self.assertEqual(result["tool_results"][-1]["tool_name"], result["next_tool"])

    @patch.object(agent, "GEMINI_API_KEY", "test-only")
    @patch.object(agent, "_call_gemini_triage")
    def test_model_validation_and_error_redaction(self, call):
        valid = dict(category="billing", priority="P1", confidence=0.9,
                     next_tool="lookup_policy_tool", reasoning="A charge", why="Check invoice")
        call.return_value = valid
        self.assertEqual(agent.run_triage_agent("Invoice")["confidence"], 0.9)
        for fields in ({"priority": "P0"}, {"confidence": 0.59}):
            call.return_value = dict(valid, **fields)
            result = agent.run_triage_agent("Invoice")
            self.assertEqual(result["next_tool"], "human_escalation_tool")
            self.assertEqual(len(result["tool_results"]), 4)
        for invalid in (None, [], "bad", float("nan"), True, 1.1):
            call.return_value = dict(valid, confidence=invalid)
            result = agent.run_triage_agent("Invoice")
            self.assertEqual(result["model_used"], "fallback_rule_based_after_error")
        call.side_effect = RuntimeError("sensitive diagnostic")
        result = agent.run_triage_agent("Invoice")
        self.assertNotIn("sensitive diagnostic", json.dumps(result))

    @patch.object(agent, "GEMINI_API_KEY", "test-only")
    @patch.object(agent, "_call_gemini_triage")
    def test_local_mode_never_calls_gemini(self, call):
        agent.run_triage_agent("Payment failed", use_gemini=False)
        call.assert_not_called()
