"""Streamlit support workspace."""
import json
import os
import sqlite3
from collections import Counter

import streamlit as st

from agent import CATEGORIES, GEMINI_API_KEY, PRIORITIES, run_triage_agent
from evaluation import evaluate, examples
from tickets import STATUSES, TicketStore

st.set_page_config(page_title="Smart Ticket · Support", page_icon=":material/confirmation_number:",
                   layout="wide")

DB_PATH = os.getenv("TICKET_DB_PATH", "").strip() or ":memory:"
PAGES = {
    "New ticket": "add_circle",
    "Dashboard": "space_dashboard",
    "Ticket queue": "inbox",
    "Evaluation": "science",
}
COLORS = {"P0": "red", "P1": "orange", "P2": "blue"}
SAMPLE_NAMES = [
    "Missing order", "Login issue", "App crash", "Missed appointment", "Account takeover",
    "Pricing question", "Refund request", "Website outage", "Duplicate charge", "Profile update",
]


def ticket_code(number):
    return f"TKT-{number:05d}"


def navigate(page, ticket_id=None):
    st.session_state.page = page
    st.session_state.ticket_id = ticket_id


def sidebar():
    with st.sidebar:
        st.subheader(":primary[:material/confirmation_number:] Smart Ticket")
        st.caption("SUPPORT WORKSPACE")
        with st.container(key="navigation"):
            for name, icon in PAGES.items():
                active = st.session_state.page == name
                st.button(name, icon=f":material/{icon}:", width="stretch",
                          type="primary" if active else "tertiary",
                          on_click=navigate, args=(name,))
        st.divider()
        if DB_PATH == ":memory:":
            st.markdown("**:material/lock: Session only**")
            st.caption("Tickets disappear when the session ends. Download results to keep a copy.")
        else:
            st.markdown("**:material/database: Shared SQLite file**")
            st.caption("Everyone with access to this app can view and edit saved tickets.")
        st.caption("Replies are drafts. Review flags stay in this workspace.")


def new_ticket(store):
    st.title("New ticket")
    st.caption("Classify a request, check the support policy and prepare a reply.")
    editor, guide = st.columns([2, 1], gap="large")
    with editor:
        st.subheader("Customer request")
        cases = examples()
        samples = {name: case["input"] for name, case in zip(SAMPLE_NAMES, cases)}
        sample = st.selectbox("Start with an example", ["Write my own", *samples])
        request = samples.get(sample, {})
        metadata = request.get("metadata", {})
        with st.form(f"intake-{sample}"):
            message = st.text_area("Message", request.get("ticket_text", ""), height=150,
                                   placeholder="Describe what happened and who is affected.",
                                   max_chars=8000)
            left, middle, right = st.columns(3)
            tiers = ["standard", "premium", "enterprise"]
            channels = ["app", "email", "phone", "website", "whatsapp"]
            tier = left.selectbox("Customer tier", tiers, tiers.index(metadata.get("customer_tier", "standard")))
            channel = middle.selectbox("Channel", channels, channels.index(metadata.get("channel", "app")))
            previous = right.number_input("Previous tickets", min_value=0,
                                          value=metadata.get("previous_tickets", 0))
            use_gemini = st.toggle("Use Gemini", value=bool(GEMINI_API_KEY),
                                   disabled=not GEMINI_API_KEY)
            if GEMINI_API_KEY:
                st.caption("When enabled, Gemini receives the message and ticket details. Remove sensitive information.")
            else:
                st.caption("Local rules are active. Configure a Gemini API key to enable AI triage.")
            submit = st.form_submit_button("Run triage and save", type="primary",
                                           icon=":material/arrow_forward:", width="stretch")
        if submit:
            if not message.strip():
                st.error("Enter a message before running triage.")
                return
            details = {"customer_tier": tier, "channel": channel, "previous_tickets": previous}
            with st.spinner("Checking the ticket and support policies…"):
                result = run_triage_agent(message.strip(), details, use_gemini=use_gemini)
                ticket_id = store.create(message, details, result)
            navigate("Ticket queue", ticket_id)
            st.rerun()
    with guide:
        st.subheader("Priority guide")
        for priority, label in zip(PRIORITIES, ("Critical", "High", "Routine")):
            st.badge(f"{priority} · {label}", color=COLORS[priority])
            st.write({
                "P0": "Suspected fraud, account compromise or a complete outage.",
                "P1": "Blocked access, payment issues or delays that need quick follow-up.",
                "P2": "General questions, profile changes and routine requests.",
            }[priority])
        st.divider()
        st.caption("Critical tickets and scores below 60% go to human review. Local scores are rule estimates.")


def show_rows(rows):
    for row in rows:
        with st.container(border=True):
            info, action = st.columns([5, 1], vertical_alignment="center")
            with info:
                st.markdown(f"**{ticket_code(row['id'])}**  ·  "
                            f":{COLORS[row['priority']]}-badge[{row['priority']}]  "
                            f"**{row['category'].title()}**  ·  {row['status']}")
                message = " ".join(row["message"].split())
                st.text(message[:150] + ("…" if len(message) > 150 else ""))
                st.caption(row["created"][:16].replace("T", " ") + " UTC")
            action.button("View", key=f"view_{row['id']}", width="stretch",
                          on_click=navigate, args=("Ticket queue", row["id"]))


def dashboard(store):
    st.title("Dashboard")
    rows = store.summaries()
    if not rows:
        st.info("Your dashboard will show ticket volume and review workload after the first triage.")
        st.button("Create first ticket", on_click=navigate, args=("New ticket",), type="primary")
        return
    active = [r for r in rows if r["status"] != "Resolved"]
    counts = Counter(r["status"] for r in rows)
    metrics = {
        "All tickets": len(rows),
        "Critical · active": sum(r["priority"] == "P0" for r in active),
        "Needs review": counts["Needs review"],
        "Resolved": counts["Resolved"],
    }
    for column, (label, value) in zip(st.columns(4), metrics.items()):
        column.metric(label, value, border=True)
    categories, statuses = st.columns(2, gap="large")
    with categories:
        st.subheader("Tickets by category")
        totals = Counter(r["category"].title() for r in rows)
        st.bar_chart([{"Category": k, "Tickets": v} for k, v in totals.items()],
                     x="Category", y="Tickets", color="#116B60", height=240, horizontal=True)
    with statuses:
        st.subheader("Status breakdown")
        for status in STATUSES:
            st.progress(counts[status] / len(rows), text=f"{status} · {counts[status]}")
    st.divider()
    st.subheader("Recent tickets")
    show_rows(rows[:4])


def queue(store):
    st.title("Ticket queue")
    rows = store.summaries()
    if not rows:
        st.info("No tickets yet. Start with a customer message or one of the sample cases.")
        st.button("Create first ticket", type="primary", on_click=navigate, args=("New ticket",))
        return
    search, status, priority, category = st.columns([2, 1, 1, 1])
    query = search.text_input("Search", placeholder="Ticket ID or message").casefold().strip()
    filters = {
        "status": status.selectbox("Status", ["All", *STATUSES]),
        "priority": priority.selectbox("Priority", ["All", *PRIORITIES]),
        "category": category.selectbox("Category", ["All", *CATEGORIES]),
    }
    matches = [r for r in rows
               if query in (ticket_code(r["id"]) + " " + r["message"]).casefold()
               and all(value == "All" or r[key] == value for key, value in filters.items())]
    st.caption(f"{len(matches)} of {len(rows)} tickets · Newest first")
    if not matches:
        st.info("No matches. Try a different keyword or filter.")
        return
    page = 1
    if len(matches) > 10:
        page = st.number_input("Page", 1, (len(matches) + 9) // 10, 1)
    show_rows(matches[(page - 1) * 10:page * 10])


def ticket_details(store, ticket_id):
    ticket = store.get(ticket_id)
    result = ticket["decision"]
    metadata = ticket["metadata"]
    tools = {t["tool_name"]: t["output"] for t in result["tool_results"]}
    policy = tools["lookup_policy_tool"]
    st.button("Back to queue", icon=":material/arrow_back:", type="tertiary",
              on_click=navigate, args=("Ticket queue",))
    st.title(f"{ticket_code(ticket_id)} · {ticket['category'].title()}")
    engine = "Local rules" if result["model_used"].startswith("fallback_") else "Gemini"
    st.caption(f"{metadata['customer_tier'].title()} · {metadata['channel'].title()} · "
               f"{metadata['previous_tickets']} previous tickets · {engine}")
    st.text(ticket["message"])
    if result["model_used"] == "fallback_rule_based_after_error":
        st.warning("Gemini was unavailable or returned an invalid result. Local rules handled this ticket.")
    if ticket["status"] == "Needs review":
        st.warning("Human review requested. No external notification has been sent.")
    first, second, third = st.columns(3)
    first.metric("Priority", ticket["priority"], border=True)
    second.metric("Confidence", f"{result['confidence']:.0%}", border=True,
                  help="Heuristic or model estimate, not a calibrated probability.")
    third.metric("Status", ticket["status"], border=True)
    main, aside = st.columns([1.5, 1], gap="large")
    with main:
        st.subheader("Recommended action")
        st.text(result["why"])
        st.caption(f"Suggested team · {policy['owner']}")
        st.write(policy["rule"])
        st.caption(policy["sla"])
        st.subheader("Reply draft")
        st.text(tools["draft_acknowledgement_tool"]["draft_message"])
        match = tools["search_similar_ticket_tool"]["best_match"]
        with st.expander("Similar case from sample history"):
            if match:
                st.write(match["text"])
                st.caption(match["resolution"])
            else:
                st.write("No matching keywords in the sample cases.")
        with st.expander("Triage decision and tool activity"):
            st.json({k: v for k, v in result.items() if k not in ("tool_results", "reasoning_trace")})
            for event in result["reasoning_trace"]:
                st.caption(f"{event['step']} · {event['name'].replace('_', ' ').title()}")
                st.json(event["details"], expanded=False)
        st.download_button("Download JSON result", json.dumps(result, indent=2),
                           file_name=f"{ticket_code(ticket_id)}.json",
                           mime="application/json", icon=":material/download:", on_click="ignore")
    with aside:
        with st.form(f"update-{ticket_id}-{ticket['version']}"):
            st.subheader("Update ticket")
            status = st.selectbox("Status", STATUSES, index=STATUSES.index(ticket["status"]))
            note = st.text_area("Internal note", max_chars=2000,
                                placeholder="Describe the review, next step or resolution.")
            if st.form_submit_button("Save update", type="primary", width="stretch"):
                try:
                    store.update(ticket_id, ticket["version"], status, note)
                except ValueError as exc:
                    st.error(str(exc))
                else:
                    st.rerun()
        st.subheader("Activity")
        for event in ticket["activity"]:
            st.caption(f"{event['changed'][:16].replace('T', ' ')} UTC · {event['status']}")
            st.text(event["note"])


def evaluation():
    st.title("Evaluation")
    st.caption("Offline comparison against the labelled examples. No Gemini requests or tickets are created.")
    rows = evaluate()
    if not rows:
        st.info("No labelled examples available.")
        return
    for column, key in zip(st.columns(3), ["Baseline", "Local rules", "Action matched"]):
        correct = sum(row[key] if key == "Action matched" else row[key] == row["Expected"]
                      for row in rows)
        column.metric(key, f"{correct} / {len(rows)}", border=True)
    st.write("Baseline and local scores require both category and priority to match. "
             "The last score checks the local recommendation separately.")
    st.dataframe(rows, hide_index=True, width="stretch", height="content")
    st.caption("These examples informed the rules. Use independent tickets to estimate real-world performance.")


def main():
    st.html("""<style>
        .stMainBlockContainer {max-width: 1240px; padding-top: 3.75rem;}
        .st-key-navigation button {justify-content: flex-start; padding: .65rem 1rem;}
        [data-testid="stMetricValue"] {font-variant-numeric: tabular-nums;}
        [data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {padding-top: 2rem;}
        h1 {letter-spacing: -.035em;}
        [data-testid="stText"] {font-family: inherit; overflow-wrap: anywhere;}
    </style>""")
    if "page" not in st.session_state:
        navigate("New ticket")
    if "store" not in st.session_state:
        st.session_state.store = TicketStore(DB_PATH)
    store = st.session_state.store
    sidebar()
    if st.session_state.ticket_id is not None:
        ticket_details(store, st.session_state.ticket_id)
    elif st.session_state.page == "New ticket":
        new_ticket(store)
    elif st.session_state.page == "Dashboard":
        dashboard(store)
    elif st.session_state.page == "Evaluation":
        evaluation()
    else:
        queue(store)


if __name__ == "__main__":
    try:
        main()
    except sqlite3.Error:
        st.error("Ticket storage is unavailable. Check the configured database path and file permissions.")
