# Smart Ticket Triage Agent

A Streamlit workspace for classifying support requests, reviewing urgent cases and tracking work through resolution. Try the ten included examples without an API key.

[Repository](https://github.com/Abhijeet01khot/smart-ticket-triage-agent) · [Hosted demo](https://smart-ticket-triage-agent.streamlit.app/) (may run an earlier version)

## Run locally

From the repository root, use Python 3.11 or newer. On Windows with PowerShell, run the following commands. Skip the first command if you already have a working virtual environment.

```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

On macOS or Linux, replace `.\venv\Scripts\python.exe` with `venv/bin/python`. Open the local address Streamlit prints.

## Try a complete review

1. On **New ticket**, choose **Website outage**. Turn off **Use Gemini** for a repeatable local result.
2. Select **Run triage and save**. The local classifier assigns Technical, P0 and Needs review. Inspect the suggested team, response target, reply draft and tool activity.
3. Change the status to **In progress**, add an internal note and select **Save update**. Add another note to resolve the ticket once service is restored.
4. Open **Dashboard** to check the counts. Search by ID or message in **Ticket queue**, open the ticket and change its status again to reopen it.
5. Use **Evaluation** to compare local rules with the original keyword baseline. Evaluation leaves the queue untouched.

## Configuration and data

The app reads environment variables or a local `.env` file. Use `.env.example` as a reference. Restart Streamlit after changing settings.

| Variable | Default | Behaviour |
| --- | --- | --- |
| `GEMINI_API_KEY` | Empty | Enables the Gemini toggle. When enabled, the message, tier, channel and previous ticket count go to Gemini. |
| `GEMINI_MODEL` | `gemini-3.8-flash` | Select a model available to your account. A failed request or invalid decision falls back to local rules. |
| `TICKET_DB_PATH` | `:memory:` | Creates a separate SQLite database per Streamlit session. Ending the session loses its tickets. |

**Persistent local use.** Set `TICKET_DB_PATH=tickets.sqlite3` to keep tickets between runs. SQLite stores messages, metadata, original results and activity notes in plain text. Every visitor to that instance can view and edit the same queue. Keep file storage on a trusted private instance. Leave this variable unset on a public demo. There is no authentication or tenant isolation for shared storage.

**Exports.** The JSON download contains the original decision, message, metadata and tool activity. Later status changes and internal notes remain in the workspace. Use fictional data for demos and keep credentials and ticket exports out of Git.

## Triage behaviour

The agent assigns one of six categories (billing, technical, account, delivery, refund or general) and one priority.

| Priority | Handling | Typical example |
| --- | --- | --- |
| P0 | Immediate human review | Compromised account or complete outage |
| P1 | Prompt follow-up | Payment deducted or access blocked |
| P2 | Routine request | Pricing or profile update |

Gemini can use the optional metadata. Local rules rely on the message alone. Scores are estimates. A P0 decision, score below 0.60 or explicit escalation recommendation starts a ticket in **Needs review**.

Python always looks up the sample policy, checks six sample resolutions using keyword overlap and drafts an acknowledgement. The `next_tool` field records the recommended action. A review flag stays in the queue. Agents must send replies and contact teams separately. Policy deadlines are reference targets only.

## Evaluation and tests

```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests -v
```

The tests exercise the local classifier, mocked model responses, SQLite history, session isolation and Streamlit interactions. No live Gemini key is needed.

On the ten bundled examples the baseline matches category and priority together on 7/10 cases and the updated local rules match on 10/10. The recommended action matches on 10/10. These are regression checks on examples used to develop the rules. Measure generalisation on a separate labelled set before relying on the classifier.

## Project map

| Path | Responsibility |
| --- | --- |
| `app.py`, `.streamlit/config.toml` | Streamlit screens and theme |
| `agent.py` | Gemini integration, decision validation, local rules and tool orchestration |
| `tools.py` | Sample policies, historical matches, reply templates and review flags |
| `tickets.py` | SQLite persistence and versioned activity history |
| `baseline.py`, `evaluation.py`, `examples/` | Offline comparison and labelled examples |
| `tests/` | Automated checks |

## Roadmap

- **Support operations** — authenticated users, role-based access, shared PostgreSQL storage, assignments and deadline alerts.
- **AI assistance** — summaries, multilingual replies and retrieval from approved policies and resolved tickets, with references.
- **Evaluation** — independent test data, critical-ticket recall, latency and cost measurements before introducing more agents.

## Original assignment notes

### AI Use Log

### ChatGPT

Approximate usage: 35-45 messages.

Used for:

- Understanding the assignment requirements
- Choosing the AI/ML Q2 Triage Agent problem
- Planning the project structure
- Writing initial code for the Streamlit app, agent flow, callable tools, examples, and README
- Debugging Python setup, Streamlit run issues, Git commands, and GitHub upload
- Improving the README and submission content

### Google Gemini API

Gemini API support is implemented in the code as the optional LLM decision layer.

However, the repository does not include a real API key because `.env` is intentionally ignored for security. If a reviewer adds a valid `GEMINI_API_KEY` in a local `.env` file, the app can call Gemini for structured triage decisions.

For reliability during review, I also implemented a fallback rule-based triage mode. This allows the Streamlit app to run even when no Gemini API key is configured.

### Honesty Note

I used AI assistance heavily for planning, code generation, debugging, and README writing. I reviewed the generated code, tested it locally, committed it to GitHub, and kept the project focused on the assignment requirements.

---

## Author

Abhijeet Khot

Repository name:

```text
smart-ticket-triage-agent
```
