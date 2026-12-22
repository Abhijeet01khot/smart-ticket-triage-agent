"""Streamlit support workspace."""
import json
import os
from contextlib import closing
from collections import Counter

import streamlit as st

from agent import CATEGORIES, GEMINI_API_KEY, PRIORITIES, run_triage_agent
from evaluation import evaluate, examples
from gemini_runtime import ERROR_MESSAGES, GeminiSession, RequestLimits
from ml.predict import ModelUnavailable, load_models
from tickets import STATUSES, STORAGE_ERRORS, TicketStore
from tools import lookup_policy_tool
from workspace import identify, performance, reply_panel, review_panel, sign_out

st.set_page_config(page_title="Smart Ticket · Support", page_icon=":material/confirmation_number:",
                   layout="wide")

DB_PATH = os.getenv("TICKET_DB_PATH", "").strip() or ":memory:"
POSTGRES_URL = os.getenv("TICKET_DATABASE_URL", "").strip()
PRIVATE = bool(POSTGRES_URL or DB_PATH != ":memory:" or os.getenv("TICKET_USERS"))
PAGES = {
    "New ticket": "add_circle",
    "Dashboard": "space_dashboard",
    "Ticket queue": "inbox",
    "Analytics": "timeline",
    "API usage": "monitoring",
    "Evaluation": "science",
}
COLORS = {"P0": "red", "P1": "orange", "P2": "blue"}
SAMPLE_NAMES = [
    "Missing order", "Login issue", "App crash", "Missed appointment", "Account takeover",
    "Pricing question", "Refund request", "Website outage", "Duplicate charge", "Profile update",
]


@st.cache_resource
def request_limits():
    def read_limit(key, default):
        value = os.getenv(key, "").strip()
        return int(value) if len(value) <= 5 and value.isdecimal() and 0 < int(value) <= 10000 else default

    return RequestLimits(read_limit("GEMINI_USER_RPM", 5), read_limit("GEMINI_APP_RPM", 10))


def ticket_code(number):
    return f"TKT-{number:05d}"


def navigate(page, ticket_id=None):
    st.session_state.page = page
    st.session_state.ticket_id = ticket_id


def sidebar(store):
    with st.sidebar:
        st.subheader(":primary[:material/confirmation_number:] Smart Ticket")
        st.caption("SUPPORT WORKSPACE")
        with st.container(key="navigation"):
            for name, icon in PAGES.items():
                if name in ("API usage", "Evaluation") and store.role != "admin":
                    continue
                active = st.session_state.page == name
                st.button(name, icon=f":material/{icon}:", width="stretch",
                          type="primary" if active else "tertiary",
                          on_click=navigate, args=(name,))
        st.divider()
        if PRIVATE:
            st.text(f"{store.actor} · {store.role.title()}")
            st.button("Sign out", on_click=sign_out, icon=":material/logout:")
        if POSTGRES_URL:
            st.markdown("**:material/database: Private PostgreSQL**")
        elif DB_PATH == ":memory:":
            st.markdown("**:material/lock: Session only**")
            st.caption("Tickets disappear when the session ends. Download results to keep a copy.")
        else:
            st.markdown("**:material/database: Private SQLite file**")
            st.caption("Signed-in teammates share the saved ticket queue.")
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
        modes = []
        try:
            load_models()
        except ModelUnavailable:
            st.caption("Local ML is unavailable. Auto will use offline rules and flag tickets for review.")
        else:
            modes.append("Local ML")
        if GEMINI_API_KEY or not modes:
            modes.append("Auto")
        if GEMINI_API_KEY:
            modes.append("Gemini")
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
            preferred = st.session_state.get("preferred_mode", modes[0])
            mode = st.radio("Triage mode", modes, index=modes.index(preferred) if preferred in modes else 0,
                            horizontal=True, disabled=len(modes) == 1)
            if "Local ML" in modes:
                st.caption("Local ML works offline. Every local prediction goes to human review.")
            if GEMINI_API_KEY and "Local ML" in modes:
                st.caption("Auto tries Local ML first and may send difficult or repeat requests to Google. "
                           "Gemini sends requests directly to Google.")
            elif GEMINI_API_KEY:
                st.caption("Gemini sends ticket details to Google.")
            submit = st.form_submit_button("Run triage and save", type="primary",
                                           icon=":material/arrow_forward:", width="stretch")
        if submit:
            st.session_state.preferred_mode = mode
            if not message.strip():
                st.error("Enter a message before running triage.")
                return
            details = {"customer_tier": tier, "channel": channel, "previous_tickets": previous}
            with st.spinner("Checking the ticket and support policies…"):
                result = run_triage_agent(message.strip(), details, mode=mode,
                                          session=st.session_state.gemini, approved=store.approved())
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
        st.caption("All Local ML suggestions, critical tickets and scores below 60% go to human review.")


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
                     x="Category", y="Tickets", color=st.get_option("theme.primaryColor") or "#1D4ED8",
                     height=240, horizontal=True)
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
    usage = result.get("usage")
    engine = "Local rules" if result["model_used"].startswith("fallback_") else "Gemini"
    if result["model_used"] == "local_ml":
        engine = "Local ML"
    elif usage and usage["route"] == "Cache":
        engine = "Gemini · cached decision"
    st.caption(f"{metadata['customer_tier'].title()} · {metadata['channel'].title()} · "
               f"{metadata['previous_tickets']} previous tickets · {engine}")
    st.text(ticket["message"])
    if ticket["review"]:
        st.caption(f"Original suggestion · {result['category'].title()} / {result['priority']}")
    if match := result.get("learned_from"):
        st.info(f"Used approved example {ticket_code(match['ticket_id'])} · {match['similarity']:.0%} text similarity.")
    if usage:
        total = usage["total_tokens"]
        tokens = f"{total:,} reported tokens" if total is not None else "Token count unavailable"
        st.caption(f"{usage['mode']} mode · {usage['attempts']} API attempts · {tokens}")
        if usage.get("auto_reason"):
            st.caption(f"Auto · {usage['auto_reason']}")
        if usage["route"] == "Fallback":
            code = usage["errors"][-1]
            prefix = "" if code == "local_ml" else f"{code} · "
            st.warning(f"{prefix}{ERROR_MESSAGES[code]} {engine} handled this ticket.")
        if any(event["name"] == "priority_override" for event in result["reasoning_trace"]):
            st.info("Local rules raised the priority to P0 for immediate review.")
    elif result["model_used"] == "fallback_rule_based_after_error":
        st.warning("Gemini was unavailable or returned an invalid result. Local rules handled this ticket.")
    if ticket["status"] == "Needs review":
        st.warning("Human review requested. No external notification has been sent.")
    first, second, third = st.columns(3)
    first.metric("Priority", ticket["priority"], border=True)
    if result.get("comparison"):
        raw, rules = result["comparison"]["model"], result["comparison"]["rules"]
        second.metric("Model and rules", "Agree" if raw == rules else "Differ", border=True,
                      help="Compares category and priority. Agreement does not guarantee correctness.")
        st.caption(f"Local ML · {raw['category'].title()} / {raw['priority']}   |   "
                   f"Local rules · {rules['category'].title()} / {rules['priority']}")
    else:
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
        reply_panel(store, ticket)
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
        review_panel(store, ticket)
        st.subheader("Activity")
        for event in ticket["activity"]:
            st.caption(f"{event['changed'][:16].replace('T', ' ')} UTC · {event['status']}")
            st.text(event["note"])


def api_usage(store):
    store.require_admin()
    st.title("API usage")
    st.caption("Based on saved tickets in this workspace. Google's project quota covers other apps and keys too.")
    limits = st.session_state.gemini.limits
    st.caption(f"Rolling limits per minute · {limits.user_rpm} per user or anonymous session "
               f"· {limits.app_rpm} across this app process")
    rows = store.usage_history()
    if not rows:
        st.info("Create a new ticket to see usage. Earlier tickets without usage data are excluded.")
        return
    counts = Counter(row["route"] for row in rows)
    attempts = sum(row["attempts"] for row in rows)
    errors = Counter(code for row in rows for code in row["errors"])
    total = sum(row["total_tokens"] or 0 for row in rows)
    for column, (label, value) in zip(st.columns(4), [
        ("API attempts", attempts), ("Tokens", total),
        ("Cache hits", counts["Cache"]), ("Fallbacks", counts["Fallback"]),
    ]):
        column.metric(label, f"{value:,}", border=True)
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Decision source")
        for route in ("Local ML", "Gemini", "Cache", "Fallback", "Local"):
            if route == "Local" and not counts[route]:
                continue
            label = "Local rules" if route == "Local" else route
            st.progress(counts[route] / len(rows), text=f"{label} · {counts[route]}")
    with right:
        st.subheader("Token breakdown")
        for label, key in [("Input", "input_tokens"), ("Output", "output_tokens"),
                           ("Thinking", "thinking_tokens")]:
            st.write(f"{label} · **{sum(row[key] or 0 for row in rows):,}**")
        unknown = attempts - sum(bool(row["attempts"]) and row["total_tokens"] is not None for row in rows)
        st.caption(f"{unknown} attempts without reported totals. Missing counts are excluded.")
    if errors:
        with st.expander("Errors and limits, including recovered retries", expanded=True):
            for code, count in errors.most_common():
                st.write(f"**{count} × {code}** · {ERROR_MESSAGES[code]}")
    st.subheader("Ticket activity")
    st.dataframe([{
        "Ticket": ticket_code(row["id"]), "UTC": row["created"][:16].replace("T", " "),
        "Mode": row["mode"], "Source": row["route"], "Attempts": row["attempts"],
        "Input": row["input_tokens"], "Output": row["output_tokens"],
        "Thinking": row["thinking_tokens"], "Total": row["total_tokens"],
        "Errors": ", ".join(row["errors"]),
    } for row in rows], hide_index=True, width="stretch")
    st.caption("Tokens include reported usage only. Reply requests are separate rows. Every submission saves a separate ticket. Identical messages and metadata can reuse a "
               "Gemini decision in this session for 10 minutes.")


def evaluation():
    st.title("Evaluation")
    st.caption("Offline comparison against the labelled examples. No Gemini requests or tickets are created.")
    try:
        rows = evaluate(load_models())
    except ModelUnavailable:
        rows = evaluate()
        st.caption("Local ML is unavailable. Showing the offline rules comparison.")
    if not rows:
        st.info("No labelled examples available.")
        return
    keys = ["Baseline", "Local rules"]
    if "Local ML" in rows[0]:
        keys.append("Local ML")
    keys.append("Action matched")
    for column, key in zip(st.columns(len(keys)), keys):
        correct = sum(row[key] if key == "Action matched" else row[key] == row["Expected"]
                      for row in rows)
        column.metric(key, f"{correct} / {len(rows)}", border=True)
    st.write("Scores require both category and priority to match. Local ML shows the raw prediction "
             "before any priority override. Action matched checks the rule-based recommendation.")
    st.dataframe(rows, hide_index=True, width="stretch", height="content")
    st.caption("These examples informed the rules. Use independent tickets to estimate real-world performance.")


def render(store):
    if "page" not in st.session_state:
        navigate("New ticket")
    if "gemini" not in st.session_state:
        st.session_state.gemini = GeminiSession(request_limits(), store.actor if PRIVATE else None)
    sidebar(store)
    page = st.session_state.page
    if st.session_state.ticket_id is not None:
        ticket_details(store, st.session_state.ticket_id)
    elif page == "New ticket":
        new_ticket(store)
    elif page == "Dashboard":
        dashboard(store)
    elif page == "Analytics":
        performance(store)
    elif page == "API usage" and store.role == "admin":
        api_usage(store)
    elif page == "Evaluation" and store.role == "admin":
        evaluation()
    else:
        queue(store)


def main():
    st.html("""<style>
        .stMainBlockContainer {max-width: 1240px; padding-top: 3.75rem;}
        .st-key-navigation button {justify-content: flex-start; padding: .65rem 1rem;}
        [data-testid="stMetricValue"] {font-variant-numeric: tabular-nums;}
        [data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {padding-top: 2rem;}
        h1 {letter-spacing: -.035em;}
        [data-testid="stText"] {font-family: inherit; overflow-wrap: anywhere;}
    </style>""")
    actor, role = identify(PRIVATE)
    if POSTGRES_URL or DB_PATH != ":memory:":
        with closing(TicketStore(DB_PATH, actor=actor, role=role, postgres_url=POSTGRES_URL)) as store:
            render(store)
    else:
        if "store" not in st.session_state:
            st.session_state.store = TicketStore(actor=actor, role=role)
        st.session_state.store.role = role
        render(st.session_state.store)


if __name__ == "__main__":
    try:
        main()
    except STORAGE_ERRORS:
        st.error("Ticket storage is unavailable. Check the database settings, driver and permissions.")
