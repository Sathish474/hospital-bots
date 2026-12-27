# Hospital Bots

A Python project for building agent bots to support hospital administrators and
doctors. The initial scaffold is intentionally small; domain workflows and
integrations can be added as requirements become clearer.

## Getting started

Requires Python 3.11 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[ingestion,agent-ui]"
hospital-bots-load-data
streamlit run src/hospital_bots/web_app.py
```

The Streamlit UI lets you switch between `HospitalAdminAgent` and
`HospitalDoctorAgent`. The Doctor agent also uses the Pinecone index, so finish
vector ingestion before starting it. Both agents use LangChain's `create_agent`
with the OpenAI chat model configured by `OPENAI_CHAT_MODEL` (default:
`gpt-4o-mini`). The UI reports tools used and estimated OpenAI token costs for
each answer; Pinecone hosting and query charges are not included.

The existing `hospital-bots --agent admin|doctor` command remains available as
a terminal chat using the original direct OpenAI tool-calling loop.

## LangSmith tracing and cost reporting

Add these settings to the project-root `.env` file to trace agent runs:

```dotenv
LANGSMITH_API_KEY=your-langsmith-api-key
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
evaluations or score answer quality. A benchmark dataset and evaluators remain
future work.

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
- `src/hospital_bots/langchain_runtime.py` — adapters for LangChain agents/tools
- `src/hospital_bots/web_app.py` — Streamlit chat UI with usage and tracing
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
