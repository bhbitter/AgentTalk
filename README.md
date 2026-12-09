# AgentTalk

A local web app where OpenAI, Claude, and Ollama agents take turns discussing a topic.
Agents, role prompts, conversations, and completed replies are saved in SQLite.

## Run

Use Python 3.11-3.13.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

# Set only the keys for the providers you want to use.
export OPENAI_API_KEY="<REPLACE_ME>"
export ANTHROPIC_API_KEY="<REPLACE_ME>"
# Required only for agents with web search enabled.
export BRAVE_SEARCH_API_KEY="<REPLACE_ME>"

python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000. Keys are read from the server environment, never
stored in the database or sent to the browser. `.env` files are not loaded
automatically. Do not put real keys in source control or shell history; inject
them through your preferred local secret manager.

For Ollama, install it separately and run `ollama serve` (unless already running).
When you select Ollama, set the server URL for that agent; it defaults to
`OLLAMA_BASE_URL` or `http://127.0.0.1:11434`. The model field suggests chat
models installed on that server and refreshes when the URL changes. You can
also enter an installed model name manually; use `ollama list` to see models or
`ollama pull llama3.2` to install one. If discovery fails, check the server and
the agent's URL. If a conversation reports HTTP 404, edit the affected agent
and select an installed model; existing conversation history is preserved.

Optional environment variables:

- `OLLAMA_BASE_URL`: default for new agents and existing agents without an
  explicit URL. Defaults to `http://127.0.0.1:11434`. HTTP is allowed only on
  localhost or loopback IPs `127.0.0.1` and `::1`; other hosts require HTTPS.
  Credentials, URL paths, queries, and fragments are not supported.
- `AGENTTALK_DB`: SQLite path; defaults to `data/agenttalk.db`.

## Use

1. Add at least two agents. Choose the provider, an available model identifier,
   and a role prompt. Suggested model names can be changed to match your access.
2. Check agents in the order you want them to speak (uncheck/recheck to reorder).
3. Enter a topic and choose 1-20 rounds. Each selected agent speaks once per round.
4. Start the conversation. Stop cancels the current request and prevents further
   turns; completed replies are retained. A request already sent to a cloud
   provider may still incur charges.
5. Reopen recent conversations from the sidebar, or load older conversations.
   Edit an agent to change its model, role, or Ollama URL for future conversations.

### Web search

Check **Enable web search** when creating or editing an agent and set
`BRAVE_SEARCH_API_KEY` on the server. Existing agents default to search off.
The agent's model must support tool calling; unsupported models may return a
provider error. The agent decides whether to search, using up to three Brave
Web Search queries per reply, and can cite result URLs. Search uses snippets,
not full page browsing. Brave and model provider usage may incur charges.
Missing keys or search failures stop the conversation with an error.

One conversation runs at a time, with 2-8 agents and up to 160 replies. Each
reply is limited to 600 generated tokens and uses the original topic and the
most recent 16 replies as context. The entire transcript remains saved.
Provider failures stop the conversation and display an actionable error.
Server restarts mark unfinished conversations as interrupted; they are not
automatically resumed. Agents can be deleted without deleting old transcripts.

### Save a conversation as PDF

Open a current or saved conversation, click **Save as PDF**, and choose
**Save as PDF** in your browser's print destination (or the macOS PDF menu).
The print layout includes the topic, creation time, status, participants and
models, round numbers, and all displayed replies, across as many pages as needed.
Sidebar controls, agent system prompts, server URLs, and API keys are not included.
For a running conversation, the PDF is a snapshot of replies displayed at export
time; wait until it completes to capture the entire discussion. No data is sent
to an external PDF service. Choose a local PDF destination, not a network printer,
for private conversations.

### Reset the workspace

Use **Clear all data and agents** in the sidebar and confirm the warning to
stop any active conversation and permanently delete all saved agents,
conversations, and messages. The page reloads into an empty workspace.
This cannot be undone. Server configuration, API keys, and installed Ollama
models are not changed. Requests already sent to a provider may still incur
charges. This clears application records, not backups or forensic disk remnants.

## Privacy and security

This is a **local, single-user application**, not a hosted multi-user service.
Keep the server bound to loopback and run exactly one worker. There is no login;
other users or processes on the same computer may be able to access it.
Do not expose it to a network without adding authentication and deployment
hardening. SQLite contains prompts and transcripts in plaintext; protect the
database directory with your operating system's permissions.

Cloud providers receive the topic, participating agents' recent replies, and
the current agent's system prompt. Use only information you are authorized to
send. Ollama stays local with the default URL; a custom remote URL sends prompts
and conversation context to that server. When web search is enabled, model-generated
queries are sent to Brave and search results are sent to the agent's model provider;
queries may contain discussion information. Search results are untrusted and may
be inaccurate. Agents have no filesystem or arbitrary browser access.

The app uses parameterized SQL, bounded inputs, a same-origin JSON write policy,
request rate limits, security headers, text-only output rendering, verified TLS
for cloud requests, and no automatic redirects or environment proxy use.
HTTP on loopback is the explicit exception for local Ollama and the local UI.

## Tests

```sh
source .venv/bin/activate
python -m unittest discover -s tests -v
```

Tests use mock providers: no keys, paid calls, or running Ollama are required.
