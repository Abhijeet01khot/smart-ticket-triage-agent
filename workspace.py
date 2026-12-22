"""Private sign-in, ticket reviews and performance reporting."""
import os
import time
from datetime import datetime, timezone

import streamlit as st

from access import LoginGate, accounts
from agent import CATEGORIES, PRIORITIES, GEMINI_API_KEY, generate_reply
from gemini_runtime import ERROR_MESSAGES
from operations import OFFICE, analytics, sentiment, service_level
from tools import draft_acknowledgement_tool


@st.cache_resource
def login_gate():
    return LoginGate()


def sign_out():
    if "store" in st.session_state:
        st.session_state.store.close()
    st.session_state.clear()


def identify(private):
    if not private:
        return "demo", "admin"
    try:
        users = accounts(os.getenv("TICKET_USERS", ""))
    except (ValueError, TypeError):
        users = {}
    if not users:
        st.error("Private storage requires configured accounts. Run python -m access and set TICKET_USERS.")
        st.stop()

    now = time.monotonic()
    if "identity" in st.session_state:
        name, credential, last = st.session_state.identity
        user = users.get(name)
        if user and user["hash"] == credential and now - last < 1800:
            st.session_state.identity = (name, credential, now)
            return name, user["role"]
        sign_out()
        st.rerun()

    st.title("Smart Ticket")
    st.caption("Sign in to the private support workspace.")
    with st.form("login", clear_on_submit=True):
        name = st.text_input("Username", max_chars=100).strip().casefold()
        password = st.text_input("Passphrase", type="password", max_chars=256)
        if st.form_submit_button("Sign in", type="primary"):
            if login_gate().verify(users, name, password):
                st.session_state.identity = (name, users[name]["hash"], now)
                st.rerun()
            st.error("Sign-in failed. Check your details or try again in a minute.")
    st.stop()


def change(action, *args):
    try:
        action(*args)
    except ValueError as exc:
        st.error(str(exc))
    else:
        st.rerun()


def review_panel(store, ticket):
    review = ticket["review"]
    if review:
        status = "Approved for learning" if review["approved"] else "Excluded from learning"
        st.caption(f"{status} by {review['actor']} · {ticket['category'].title()} / {ticket['priority']}")
    if store.role != "admin":
        return
    with st.expander("Review classification"):
        st.caption("Approved examples guide similar Local ML and Auto requests in this workspace. "
                   "The original decision stays in the activity record.")
        with st.form(f"review-{ticket['id']}-{ticket['version']}"):
            category = st.selectbox("Reviewed category", CATEGORIES,
                                    index=CATEGORIES.index(ticket["category"]), format_func=str.title)
            choices = list(PRIORITIES)
            priority = st.selectbox("Reviewed priority", choices, index=choices.index(ticket["priority"]),
                                    disabled=ticket["decision"]["priority"] == "P0")
            if st.form_submit_button("Approve for learning"):
                change(store.review, ticket["id"], ticket["version"], category, priority)
        if review and review["approved"] and st.button("Exclude from learning"):
            change(store.review, ticket["id"], ticket["version"], ticket["category"], ticket["priority"], False)


def reply_panel(store, ticket):
    st.subheader("Reply draft")
    tone = sentiment(ticket["message"])
    st.caption(f"Estimated sentiment · {tone} · English keyword check")
    fallback = draft_acknowledgement_tool(ticket["category"], ticket["priority"], ticket["message"])
    if ticket["draft"]:
        st.caption("Gemini draft · Check details before sending.")
    else:
        st.caption("Local template · Review before sending.")
    st.text(ticket["draft"] or fallback["output"]["draft_message"])
    if "reply_error" in st.session_state:
        st.warning(st.session_state.pop("reply_error"))
    if GEMINI_API_KEY:
        st.caption("Generating a draft shares the message, reference, labels, tone and policy with Google. "
                   "This can use quota even for a Local ML ticket.")
        if st.button("Generate AI draft", icon=":material/auto_awesome:"):
            with st.spinner("Preparing a reply..."):
                body, usage = generate_reply(ticket, st.session_state.gemini)
            if not body:
                st.session_state.reply_error = ERROR_MESSAGES[usage["errors"][-1]]
            change(store.save_draft, ticket, body, usage)
    else:
        st.caption("Configure Gemini to generate a personalized draft.")
    due, status = service_level(ticket, datetime.now(timezone.utc))
    st.caption(f"First response · {status} · Due {due.astimezone(OFFICE):%d %b %Y, %H:%M} IST")
    if ticket["responded"]:
        st.caption(f"First response recorded {ticket['responded'][:16].replace('T', ' ')} UTC")
    else:
        st.caption("Record the first reply after sending it outside the app. This button only logs the time.")
        if st.button("Record first response", icon=":material/schedule:"):
            change(store.record_response, ticket["id"], ticket["version"])


def performance(store):
    st.title("Analytics")
    st.caption("First responses use category targets, Monday to Friday from 09:00 to 17:00 IST. "
               "Holidays are included. Drafts and internal notes do not count as replies.")
    rows = store.summaries()
    if not rows:
        st.info("Save a ticket to start tracking response and resolution times.")
        return
    data = analytics(rows, datetime.now(timezone.utc))
    counts = data["states"]
    total = counts["Met"] + counts["Late"] + counts["Overdue"]
    hours = data["mean_hours"]
    for column, label, value in zip(st.columns(4),
            ("SLA met", "Overdue", "Late replies", "Avg. resolution"),
            (f"{counts['Met'] / total:.0%}" if total else "—", counts["Overdue"], counts["Late"],
             f"{hours:.1f} h" if hours is not None else "—")):
        column.metric(label, value, border=True)
    st.caption(f"{counts['Met']} on time out of {total} answered or overdue. "
               "Resolution uses elapsed hours from creation to latest resolution for currently resolved tickets.")
    st.subheader("Ticket volume over 30 days")
    st.line_chart(data["trend"], x="Date", y=["Created", "Resolved"], height=240,
                  color=["#1D4ED8", "#087E64"])
    st.subheader("Awaiting a first response")
    if data["pending"]:
        st.dataframe(data["pending"], hide_index=True, width="stretch")
    else:
        st.success("All tickets have a recorded first response.")
