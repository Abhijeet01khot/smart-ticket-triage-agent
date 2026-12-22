import json
import os
import re
from typing import Dict, Any, List

from dotenv import load_dotenv

from tools import (
    lookup_policy_tool,
    search_similar_ticket_tool,
    draft_acknowledgement_tool,
    human_escalation_tool,
)

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
if GEMINI_API_KEY in {"your_actual_api_key_here", "your_gemini_api_key_here", "your_actual_gemini_api_key_here"}:
    GEMINI_API_KEY = ""
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
TOOLS = {
    "lookup_policy_tool", "search_similar_ticket_tool",
    "draft_acknowledgement_tool", "human_escalation_tool",
}


CATEGORIES = [
    "billing",
    "technical",
    "account",
    "delivery",
    "refund",
    "general",
]

PRIORITIES = {
    "P0": "Critical issue that needs immediate human attention, such as fraud, security risk, complete outage, or severe customer impact.",
    "P1": "Important issue that should be handled quickly, such as payment deducted, account blocked, repeated failure, or delayed service.",
    "P2": "Normal request or low-risk issue, such as general question, plan information, or simple update request.",
}


def _fallback_rule_based_triage(ticket_text: str, metadata: Dict[str, Any]) -> Dict[str, Any]:
    """Deterministic local classification. Scores are heuristics, not probabilities."""
    text = " ".join(ticket_text.lower().split())

    def matches(pattern):
        return bool(re.search(r"\b(?:" + pattern + r")\b", text))

    outage = matches(
        r"(?:complete|total|major|global|full|widespread|service-wide) outage|"
        r"(?:completely|entirely) down|down for everyone|"
        r"(?:everyone|all users|our entire team) (?:is |are )?(?:unable to|cannot|can't) (?:access|log in)"
    )
    security = matches(r"fraud(?:ulent)?|hacked|compromised|unauthori[sz]ed|security breach")
    if outage:
        category, priority, confidence = "technical", "P0", 0.90
    elif security and matches(r"account|login|password|email"):
        category, priority, confidence = "account", "P0", 0.90
    elif matches(r"refunds?|cancel(?:led|ed|lation)?"):
        category, priority, confidence = "refund", "P2", 0.76
    elif matches(r"payments?|paid|deducted|charged|invoices?|debited|billing"):
        category, priority, confidence = "billing", "P1", 0.78
    elif matches(r"login|log in|password|otp|blocked|locked out"):
        category, priority, confidence = "account", "P1", 0.80
    elif matches(r"update|change|edit") and matches(r"phone number|email address|profile"):
        category, priority, confidence = "account", "P2", 0.78
    elif matches(r"crash(?:ing|ed|es)?|errors?|bug|not working|down|outage"):
        category, priority, confidence = "technical", "P1", 0.77
    elif matches(r"delivery|delayed|late|not received|appointment|shipment"):
        category, priority, confidence = "delivery", "P1", 0.75
    elif matches(r"account"):
        category, priority, confidence = "account", "P1", 0.72
    elif matches(r"plans?|pricing|opening hours"):
        category, priority, confidence = "general", "P2", 0.75
    else:
        category, priority, confidence = "general", "P2", 0.55

    if security or matches(r"urgent|emergency|security (?:risk|issue|incident|threat)"):
        priority = "P0"

    if priority == "P0" or confidence < 0.60:
        next_tool = "human_escalation_tool"
        why = "A critical issue requires immediate review." if priority == "P0" else (
            "The request is unclear. Ask a support agent to confirm the category."
        )
    elif category == "technical":
        next_tool = "search_similar_ticket_tool"
        why = "Check previous technical incidents for a matching fix."
    elif priority == "P2" and category != "refund":
        next_tool = "draft_acknowledgement_tool"
        why = "This appears to be a routine request. Prepare a reply for review."
    else:
        next_tool = "lookup_policy_tool"
        why = f"Check the {category} policy and verify the relevant details before responding."

    return {
        "category": category,
        "priority": priority,
        "confidence": confidence,
        "reasoning": f"Local keyword rules selected {category} and {priority}.",
        "why": why,
        "next_tool": next_tool,
    }


def _validate_decision(decision):
    if not isinstance(decision, dict):
        raise ValueError("Expected a decision object")
    score = decision.get("confidence")
    if not (
        decision.get("category") in CATEGORIES
        and decision.get("priority") in PRIORITIES
        and decision.get("next_tool") in TOOLS
        and type(score) in (float, int) and 0 <= score <= 1
        and all(isinstance(decision.get(k), str) and decision[k].strip() for k in ("why", "reasoning"))
    ):
        raise ValueError("Invalid triage fields")
    if decision["priority"] == "P0" or score < 0.60:
        decision["next_tool"] = "human_escalation_tool"
    return {key: decision[key] for key in (
        "category", "priority", "next_tool", "confidence", "reasoning", "why"
    )}


def _call_gemini_triage(ticket_text: str, metadata: Dict[str, Any]) -> Dict[str, Any]:
    """
    Calls Gemini to make the triage decision.
    The model only decides the structured triage result.
    Actual tool execution happens in Python functions below.
    """
    import google.generativeai as genai

    genai.configure(api_key=GEMINI_API_KEY)

    model = genai.GenerativeModel(GEMINI_MODEL)

    prompt = f"""
You are a support-ticket triage agent.

Your job:
Classify the ticket into one category, one priority, and choose the next tool.

Allowed categories:
{CATEGORIES}

Priority scheme:
{json.dumps(PRIORITIES, indent=2)}

Allowed next_tool values:
- lookup_policy_tool
- search_similar_ticket_tool
- draft_acknowledgement_tool
- human_escalation_tool

Rules:
- Return only valid JSON.
- Do not include markdown.
- Choose P0 only for urgent, fraud, security, safety, complete outage, or severe customer impact.
- Choose P1 for payment issues, blocked account, repeated technical failure, or delayed service.
- Choose P2 for normal requests and general questions.
- Use human_escalation_tool if confidence is below 0.60 or the case is P0.
- Include clear reasoning and why explanation.
- Confidence must be between 0 and 1.

Ticket text:
{ticket_text}

Optional metadata:
{json.dumps(metadata, indent=2)}

Required JSON format:
{{
  "category": "billing",
  "priority": "P1",
  "confidence": 0.82,
  "next_tool": "lookup_policy_tool",
  "reasoning": "Short reasoning trace explaining classification.",
  "why": "Customer-facing explanation of why this decision was made."
}}
"""

    response = model.generate_content(prompt, request_options={"timeout": 20})
    raw_text = response.text.strip()

    # Clean accidental markdown wrapping if the model adds it.
    raw_text = raw_text.replace("```json", "").replace("```", "").strip()

    return json.loads(raw_text)


def run_triage_agent(
    ticket_text: str, metadata: Dict[str, Any] | None = None, *, use_gemini: bool = True
) -> Dict[str, Any]:
    """Classify once, run the support tools and record each operation."""
    metadata = metadata or {}
    trace: List[Dict[str, Any]] = []

    def record(name, details):
        trace.append({"step": len(trace) + 1, "name": name, "details": details})

    record("input_received", {"ticket_text": ticket_text, "metadata": metadata})
    if use_gemini and GEMINI_API_KEY:
        try:
            triage = _validate_decision(_call_gemini_triage(ticket_text, metadata))
            model_used = GEMINI_MODEL
        except Exception:
            # Do not store provider exceptions in the ticket or its downloadable trace.
            record("llm_error", {
                "error": "Gemini request failed or returned an invalid decision.",
                "fallback_used": True,
            })
            triage = _fallback_rule_based_triage(ticket_text, metadata)
            model_used = "fallback_rule_based_after_error"
    else:
        triage = _fallback_rule_based_triage(ticket_text, metadata)
        model_used = "fallback_rule_based"

    record("triage_decision_created", {"model_used": model_used, "triage": triage})
    category, priority = triage["category"], triage["priority"]
    tool_results = [
        lookup_policy_tool(category),
        search_similar_ticket_tool(ticket_text),
        draft_acknowledgement_tool(category, priority, ticket_text),
    ]
    if triage["next_tool"] == "human_escalation_tool":
        tool_results.append(human_escalation_tool(
            reason=f"Priority={priority}, confidence={triage['confidence']}"
        ))
    for result in tool_results:
        record("tool_called", result)

    return {
        **triage,
        "model_used": model_used,
        "tool_results": tool_results,
        "reasoning_trace": trace,
    }
