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

## Enable Local ML

Open **New ticket** and choose **Local ML**. Try **Missing order**, then check **API usage** for zero API attempts. **Evaluation** compares raw model predictions with local rules and the baseline. The repository includes two compressed, data-only classifiers under `ml/bundled/`. A fresh checkout can run them with the standard app requirements and no API key.

**Optional retraining.** To train your own local models, install the app requirements above and run the following. The first fetch downloads public datasets. Training and prediction work offline with the verified files.

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements-ml.txt
.\venv\Scripts\python.exe -m ml.fetch
.\venv\Scripts\python.exe -m ml.train
```

Both local classifiers use TF-IDF features. The suggested priority always preserves a critical rule flag. Every Local ML decision starts in **Needs review**. The comparison shows both predictions so an agent can spot disagreement. Rules run internally for safeguards, fallback and evaluation. When the models are unavailable, Auto defaults to offline rules and flags tickets for review.

Raw datasets, private review sheets, ticket storage and local joblib files stay out of Git. The hosted models use mapped public data and the included synthetic scenarios. The priority model caught 10 of 20 external tickets marked Blocker under an approximate priority mapping. Review every local prediction. See [ML setup and evaluation](ml/README.md) for the sources and limitations.

## Streamlit Community Cloud

Deploy the `master` branch with `app.py` as the entry point. Use the root `requirements.txt`. Keep `TICKET_DB_PATH` unset for session-only storage. To enable Auto and Gemini, set `GEMINI_API_KEY` in Streamlit Secrets. The app does not download training data or run training at startup.

## Try a complete review

1. On **New ticket**, choose **Website outage**. Select **Local ML** if available or use **Auto**.
2. Select **Run triage and save**. The local classifier assigns Technical, P0 and Needs review. Inspect the suggested team, response target, reply draft and tool activity.
3. Change the status to **In progress**, add an internal note and select **Save update**. Add another note to resolve the ticket once service is restored.
4. Open **Dashboard** to check the counts. Search by ID or message in **Ticket queue**, open the ticket and change its status again to reopen it.
5. Use **Evaluation** to compare local rules with the original keyword baseline. Evaluation leaves the queue untouched.

## Configuration and data

The app reads environment variables or a local `.env` file. Use `.env.example` as a reference. Restart Streamlit after changing settings.

| Variable | Default | Behaviour |
| --- | --- | --- |
| `GEMINI_API_KEY` | Empty | Enables cloud requests in Auto and Gemini. Requests include the message, tier, channel and previous ticket count. |
| `GEMINI_MODEL` | `gemini-3.8-flash` | Select a model available to your account. A failed request or invalid decision falls back to the local decision for review. |
| `GEMINI_USER_RPM` | 5 | Attempts per rolling minute per signed-in user or anonymous session. |
| `GEMINI_APP_RPM` | 10 | Attempts per rolling minute across the Streamlit server process. |
| `TICKET_DB_PATH` | `:memory:` | Creates a separate SQLite database per Streamlit session. Ending the session loses its tickets. |

**Persistent local use.** Set `TICKET_DB_PATH=tickets.sqlite3` to keep tickets between runs. SQLite stores messages, metadata, original results and activity notes in plain text. Every visitor to that instance can view and edit the same queue. Keep file storage on a trusted private instance. Leave this variable unset on a public demo. There is no authentication or tenant isolation for shared storage.

**Exports.** The JSON download contains the original decision, message, metadata and tool activity. Later status changes and internal notes remain in the workspace. Use fictional data for demos and keep credentials and ticket exports out of Git.

## Gemini usage and reliability

Install the updated requirements before restarting Streamlit. This version uses `google-genai`. For Community Cloud, keep the key in the app's Secrets settings. The original key name still works.

| Mode | Handling |
| --- | --- |
| Local ML | Default when trained models are available. Suggest category and priority locally, then require human review. |
| Auto | Try Local ML first. If either ML or rules flag P0, keep the ticket local for immediate review. With a key, consult Gemini on disagreements, weak rule matches, possible multiple issues or previous tickets. |
| Gemini | Request a Gemini decision even for routine cases, subject to the cache and limits. Critical local indicators still trigger P0 review. |

**Try it.** With the classifiers and a key configured, submit "What are your opening hours?" in Auto with zero previous tickets. Read the routing reason and check **API usage** for one Local ML result and zero attempts. Submit the fictional request again with one previous ticket to trigger a Gemini check. A repeated request with identical metadata can reuse a successful response. Each submission creates a separate ticket.

**Auto routing.** A rule score below 0.75 counts as weak evidence. Auto also checks individual clauses for other issue categories. If Gemini fails, Auto keeps the ML suggestion for review. If local prediction fails, Auto uses rules and stays offline. Without a key, the form offers Local ML when available or offline Auto when the models are missing.

**Cache and limits.** Each session retains up to 64 validated Gemini decisions for 10 minutes, keyed by model, message and metadata. Failed requests are never cached. Each retry counts toward both rolling limits. Anonymous visitors get a session allowance. Restarting the process clears its limits, and separate instances do not coordinate. These controls cannot enforce a Google project-wide daily quota.

**Failures.** Temporary connectivity errors, timeouts and HTTP 500, 502, 503 or 504 can trigger up to two retries with increasing delays and jitter. Requests use a 25-second timeout, reduced as the 40-second retry budget runs out. A 429 pauses outbound calls across this process for at least 60 seconds. Authentication errors and invalid decisions skip retries. On failure the app saves a provisional local decision for human review. Only safe error categories appear in the ticket.

**Reading the dashboard.** API usage covers saved tickets with metrics in this workspace. It shows attempts, cache hits, errors and reported input, output, thinking and total tokens. Failed attempts may lack counts. Retries can consume additional quota. Check [AI Studio](https://aistudio.google.com/usage) for project-wide usage.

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
| `ml/`, `requirements-ml.txt` | Offline training, local classifiers, label review and metrics |
| `gemini_runtime.py` | Session cache, rate limits, retries and token accounting |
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
