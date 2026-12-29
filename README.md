# Hospital Bots

A local proof of concept for hospital administrator and doctor agents. It
combines structured SQLite lookups with Pinecone semantic retrieval and offers
both a custom Flask web interface and an optional Streamlit interface.

## Getting started

Requires Python 3.11 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[flask-ui]"
hospital-bots-load-data
hospital-bots-web
```

Open the local app at <http://127.0.0.1:5000>. The Flask UI is a custom
HTML/CSS/JavaScript page. Its default Receptionist mode uses a LangGraph router
to direct each question to `HospitalAdminAgent` or `HospitalDoctorAgent`; you
can also select either specialist directly. The router only classifies intent
and does not have access to specialist tools. Admin-only use does not initialize
Pinecone; doctor requests that search notes or knowledge require completed
vector ingestion. Each answer shows its route, tools, and estimated API cost,
including the router model call when automatic routing is used. Pinecone hosting
and query charges are not included in the estimate.

Streamlit also serves a local browser UI and supports the same receptionist and
specialist routing modes:

```bash
python -m pip install -e ".[agent-ui]"
streamlit run src/hospital_bots/web_app.py
```

The Flask UI keeps chat history in memory for the lifetime of the local server
process. Restarting the server clears conversations. It binds to `127.0.0.1`
by default; configure `HOSPITAL_BOTS_WEB_HOST` and
`HOSPITAL_BOTS_WEB_PORT` only if you intentionally want a different address.
In automatic mode the router classifies each turn as admin, doctor, or clarify.
Ambiguous, mixed-specialist, and out-of-scope requests receive a clarification
question instead of being sent to a specialist. Admin and doctor tool
permissions remain separate, and each specialist keeps its own model-message
history within the shared visible conversation.

The existing `hospital-bots --agent admin|doctor` command remains available as
a terminal chat using the original direct OpenAI tool-calling loop.

## LangSmith tracing and cost reporting

Add these settings to the project-root `.env` file to trace agent runs:

```dotenv
LANGSMITH_API_KEY=your-langsmith-api-key
LANGSMITH_ENDPOINT=https://aws.api.smith.langchain.com
LANGSMITH_PROJECT=hospital-bots-poc
LANGSMITH_TRACING=true
```

When a LangSmith key is present, tracing defaults on unless
`LANGSMITH_TRACING=false` is set. Traces include prompts, answers, and tool
inputs/outputs. Do not enable tracing with real patient data unless the
appropriate privacy, security, and compliance approvals are in place; this POC
is intended for the synthetic dataset only.

The UI estimates per-turn OpenAI cost from reported token usage and model rates.
It knows the default `gpt-4o-mini` and several common model rates, and supports
overrides via `OPENAI_CHAT_INPUT_PRICE_PER_MILLION`,
`OPENAI_CHAT_OUTPUT_PRICE_PER_MILLION`,
`OPENAI_CHAT_CACHED_INPUT_PRICE_PER_MILLION`, and
`OPENAI_EMBEDDING_PRICE_PER_MILLION`. If a custom model's rate or token usage
is unavailable, the UI reports the estimate as unavailable rather than
mispricing it. See the [OpenAI API pricing page](https://developers.openai.com/api/docs/pricing)
when configuring rates.

LangSmith tracing provides observability; it does not by itself run formal
evaluations or score answer quality. To create a synthetic benchmark dataset
and run an OpenEvals correctness judge, install the evaluation dependencies and
run:

```bash
python -m pip install -e ".[evaluation]"
hospital-bots-load-data
hospital-bots-evaluate
```

The command creates the versioned `hospital-bots-poc-eval-v1` dataset in
LangSmith the first time it runs, then reuses it for later experiments. It
includes a 2024 admissions-by-department example and a synthetic patient
profile example. Reports appear as LangSmith experiments; each run calls the
agent model and an LLM judge, so it can incur OpenAI and LangSmith usage costs.
Configure `LANGSMITH_API_KEY` and `OPENAI_API_KEY` in `.env`. The LangSmith
endpoint defaults to `https://aws.api.smith.langchain.com` when a key is
present; an explicit `LANGSMITH_ENDPOINT` value takes precedence. The doctor
agent also requires the configured Pinecone index to exist.

Use `--dataset-name`, `--experiment-prefix`, `--chat-model`, and `--judge-model`
to customize a run. Use `--help` for all options. The dataset contains
synthetic data only; do not add real patient information.

Run the tests with:

```bash
python -m unittest discover -s tests
```

## Ingest text into Pinecone

The vector ingestion command indexes only `clinical_notes.csv` and
`medical_knowledge_base.csv`. The remaining structured CSVs are loaded into
SQLite so agent tools can perform exact filters and joins. The ingestion command
uses OpenAI embeddings (`text-embedding-3-small`) and a Pinecone index
configured for **1536 dimensions** and **cosine** similarity. It creates the
index if it is missing, provided `PINECONE_CLOUD` and `PINECONE_REGION` are
configured. Pinecone creates a namespace automatically when the first vector
is upserted; there is no separate empty-namespace creation step.

Install the ingestion dependencies (also included in the combined setup above):

```bash
python -m pip install -e ".[ingestion]"
```

The project-root `.env` file lists the settings used by the command and is
gitignored. Fill in `OPENAI_API_KEY` and `PINECONE_API_KEY`; never commit or
share these secret values. The `.env` file is loaded automatically when the
ingestion command runs.

- `OPENAI_API_KEY`
- `PINECONE_API_KEY`
- `PINECONE_INDEX_NAME`
- `PINECONE_CLOUD` and `PINECONE_REGION` (required only when creating an index)

`PINECONE_INDEX_HOST` is optional and is the index host/endpoint shown in
Pinecone; leave it empty to let the SDK resolve the host from the index name.
The cloud and region are the Pinecone serverless deployment location, not the
index host. `OPENAI_EMBEDDING_MODEL`, `PINECONE_NOTES_NAMESPACE`, and
`PINECONE_KNOWLEDGE_NAMESPACE` can also be customized in `.env`. Preview the
input without credentials or network access:

```bash
hospital-bots-ingest-vectors --dry-run
```

Upload both corpora:

```bash
hospital-bots-ingest-vectors
```

Use `--source notes` or `--source knowledge` to upload just one corpus. Re-run
the command to upsert the same stable vector IDs. If the source CSV changes and
you need the namespaces to exactly reflect its current contents, pass
`--rebuild`; this deletes the selected namespaces before uploading.

Embedding and Pinecone usage may incur charges. The script stores each text
chunk with its source metadata in Pinecone so retrieval can return the text.
This dataset is synthetic; do not use this workflow to upload real patient
data.

## Load structured data and use agent tools

Import the CSV tables into the local SQLite database (default:
`data/hospital_bots.sqlite3`):

```bash
hospital-bots-load-data
```

The loader replaces the imported staging tables on each run. The admin and
doctor tool registries are available from `hospital_bots.agent_tools`; they
expose JSON-schema function definitions and deterministic handlers. The doctor
registry includes structured lookups plus Pinecone note/knowledge retrieval.
For note search, the caller must first supply candidate `admission_id` values,
so semantic search is scoped to the structured cohort instead of all notes.

## Project layout

- `src/hospital_bots/` — application package and command-line entry point
- `src/hospital_bots/agent.py` — legacy direct OpenAI tool-calling loop
- `src/hospital_bots/agents.py` — admin and doctor agent prompts/configuration
- `src/hospital_bots/cli.py` — interactive chat CLI
- `src/hospital_bots/chat_runtime.py` — shared LangChain turn, usage, and cost handling
- `src/hospital_bots/flask_app.py` — local Flask API and application entry point
- `src/hospital_bots/templates/` and `src/hospital_bots/static/` — custom web UI
- `src/hospital_bots/langchain_runtime.py` — adapters for LangChain agents/tools
- `src/hospital_bots/web_app.py` — alternate Streamlit chat UI
- `src/hospital_bots/costs.py` — token-based API cost estimates
- `src/hospital_bots/data_store.py` — CSV-to-SQLite staging loader
- `src/hospital_bots/structured_tools.py` — read-only admin and patient data tools
- `src/hospital_bots/vector_search.py` — Pinecone note and knowledge retrieval
- `src/hospital_bots/agent_tools.py` — tool schemas and admin/doctor registries
- `tests/` — automated tests
- `doctor_bot_dataset/` — synthetic CSV data for prototyping
- `docs/dataset-and-use-cases.md` — dataset map, prototype scenarios, and limitations
- `docs/agent-implementation-plan.md` — proposed data architecture and POC phases
- `src/hospital_bots/ingest_vectors.py` — Pinecone vector ingestion command

Review the dataset guide before building tools against these files. In
particular, several operational and financial fields are illustrative, and the
medical knowledge base contains older reference material rather than
patient-specific treatment guidance.

Do not use real patient information in development or test data. Add privacy,
security, and clinical-safety requirements before connecting this project to
hospital systems or using it in care workflows.
