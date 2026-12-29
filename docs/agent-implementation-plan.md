# Hospital agents POC implementation plan

## Naming

`HospitalAdminAgent` and `HospitalDoctorAgent` are clear names for two
role-focused agents. Prefer the singular `HospitalDoctorAgent` to describe one
assistant for a doctor; use `HospitalClinicalAgent` instead if its scope later
includes other clinical roles. Keep each agent's available tools specific to
its job.

## Recommended data architecture

Use a hybrid design rather than sending whole CSVs to the LLM or embedding
every column:

- **SQLite for structured records and joins.** Python includes the `sqlite3`
  module. SQLite is an embedded database, not just an in-memory database: use
  a local file for persistence, or `:memory:` for temporary runs. Load the
  patient, admission, diagnosis, procedure, condition, medication, allergy,
  physician, and note metadata CSVs into tables. Add indexes for identifiers
  used in lookups and joins.
- **Pinecone for semantic text retrieval.** Ingest the text from clinical
  notes and the medical knowledge base. Keep notes and knowledge in separate
  namespaces (or indexes if they require different embedding models). Store
  stable record identifiers and the metadata needed for filtering. The initial
  ingestion POC stores each bounded text chunk in Pinecone metadata so results
  include their source text. After the SQLite repository is implemented, the
  app can instead fetch full source text from SQLite by retrieved record ID.
  Pinecone namespaces are created implicitly by the first upsert; no empty
  namespace needs to be created separately.
- **Do not embed structured-only files.** Exact filters, numeric comparisons,
  aggregations, and joins (for example, length of stay greater than seven days
  or admissions by department) belong in SQL. This is deterministic and avoids
  embedding cost and semantic errors.
- **Use retrieval, not full-context prompting.** Embed data during ingestion,
  retrieve a small set of relevant records at question time, and give the
  agent only those records and the structured query results.

DuckDB is another embedded database, but it is not included in Python's
standard library; it is installed as a package. It can query CSVs directly and
is particularly good at analytical/columnar workloads. For this dataset and
the initial agent tools, SQLite is the simpler default: the CSVs are modest in
size, the tools need relational joins and exact lookups, and SQLite requires
no additional database dependency. Reconsider DuckDB if analytics become a
major workload or direct analysis of changing large CSVs becomes important.

## Phases

### 1. Configuration and reproducible local setup

- Add settings for the dataset path, SQLite database path, Pinecone index and
  namespaces, embedding model, and LLM provider/model. Pinecone cloud and region
  are needed only when the ingestion command must create a serverless index;
  an index host can optionally be supplied for direct connections.
- Read credentials from environment variables (or a local `.env` file that is
  added to `.gitignore`); never put API keys in source code, checked-in
  settings, logs, or prompts.
- Keep the current synthetic dataset as the only input for this POC. Do not
  upload real patient data to external services.
- Define an ingestion command that can be run repeatedly and reports row
  counts, missing required fields, and duplicate identifiers.

### 2. Import structured CSVs into SQLite

- Create tables from the CSV schemas and load the files into a local,
  persistent SQLite database.
- Use `patient_id`, `admission_id`, and `physician_id` as relational keys
  where appropriate. Use parameterized SQL in repository functions; do not
  let the LLM construct arbitrary SQL.
- Add indexes to common joins and filters, such as patient/admission IDs,
  admission dates, department, diagnosis code, and medication status.
- Keep the CSV files as the original source and make database rebuilds
  repeatable.

### 3. Build Pinecone text indexes

- **Clinical notes:** use one document per note unless a note is too long for
  the chosen embedding model; split only long notes into coherent chunks.
  Attach a stable note/chunk ID and filter metadata such as `patient_id`,
  `admission_id`, `note_type`, and `note_datetime`.
- **Knowledge base:** index the question together with its answer and topic
  context. Attach topic, question type, source, and source URL metadata.
- `medical_knowledge_base.csv` has repeated `kb_id` values, so do not use
  `kb_id` alone as the Pinecone record ID. Generate a stable unique ingestion
  ID (for example, a deterministic hash of row identity/content) and retain
  the original `kb_id` as metadata.
- Make ingestion idempotent: re-running it updates/replaces records rather
  than accumulating duplicate vectors. Record the embedding model and
  ingestion version so the index can be rebuilt when either changes.
- Keep source identifiers and provenance metadata on every vector. The initial
  POC stores the bounded text chunk with its vector; after SQLite ingestion is
  implemented, source text can be fetched by ID from SQLite instead.

### 4. Implement deterministic data tools

Build narrow Python functions over the SQLite/retrieval layer before
connecting an LLM:

- **Admin tools:** stay utilization by date/department/type; assigned
  physician admission counts; optional financial summaries with illustrative
  fields labeled.
- **Doctor tools:** patient admission lookup; admission summary with
  diagnoses and procedures; condition, medication, and allergy context;
  direct note lookup by admission.
- **Cross-file search:** `search_admissions` should apply exact structured
  filters (including a clearly defined diagnosis/condition set and a
  length-of-stay threshold) and return patient/admission IDs plus matched
  reasons and diagnosis records. The note retrieval tool can then fetch notes
  for those admissions, optionally using vector search within that candidate
  set.
- **Knowledge tool:** semantic search over the knowledge namespace; return
  source-linked general information and abstain when retrieval is weak or
  irrelevant.

Keep outputs small and structured. Include source record IDs and indicate
missing values rather than silently treating them as negative findings.

### 5. Agent runtime, UI, and tracing

- `HospitalAdminAgent` receives only administrative reporting tools.
- `HospitalDoctorAgent` receives patient/stay lookup, note retrieval, and
  cited knowledge search tools.
- The local Flask UI uses LangChain's `create_agent`, with the existing tool
  registries adapted to LangChain tools. It serves a custom HTML/CSS/JavaScript
  page and reports tools and estimated API usage per answer.
- An alternate Streamlit UI uses the same LangChain runtime. Streamlit also
  serves a local browser page, but Flask provides more control over the custom
  frontend.
- A LangGraph receptionist routes each request to the admin or doctor graph
  using structured intent classification. Users may override routing in either
  UI; ambiguous, mixed-specialist, and unsupported requests are clarified
  instead of exposing both toolsets to a single agent. Doctor/Pinecone resources
  are initialized lazily only when a doctor request is routed.
- Automatic routing adds a model call; its reported token usage and estimated
  cost are included with the specialist turn.
- The doctor agent requires the Pinecone namespaces to be populated.
- LangSmith tracing records LangChain runs when configured. Treat traces as
  potentially containing patient-related prompts and tool results; use only
  synthetic data unless the required approvals are in place.
- Per-turn usage displays reported chat and embedding tokens and estimated
  OpenAI API cost. Pinecone hosting/query charges are not included.
- The `hospital-bots --agent admin|doctor` terminal command remains available
  using the original direct OpenAI tool-calling loop.
- For cross-file questions, have the agent call deterministic tools in order:
  find candidate admissions in SQLite, retrieve only notes for those
  admissions, then compose an answer from the returned records.
- Require the answer to distinguish structured facts from note text and
  general knowledge. Include record/source references in the response.
- Keep both agents read-only for this POC; there is no chart write-back.

### 6. Initial LangSmith evaluation

- `hospital-bots-evaluate` creates the versioned
  `hospital-bots-poc-eval-v1` dataset once and reuses it for later runs.
- The starter dataset covers 2024 admission totals by department and a
  synthetic patient profile. Reference answers are read from SQLite.
- The command evaluates both agent targets with an OpenEvals correctness judge
  and publishes each run as a LangSmith experiment.
- Test SQL filters and joins independently from the LLM.
- Test retrieval relevance (for example, whether the expected note or
  knowledge answer appears in the top results), knowledge citations, and
  whether the agent abstains when there is no relevant result.
- Track tool selection, answer correctness against the expected records,
  latency, embedding/query usage, and LLM token usage.
- Use only the synthetic data for these tests. The notes are generated
  examples, and the knowledge base contains older reference material; neither
  should be treated as clinical ground truth.
- LangSmith tracing is observability, not evaluation. The initial benchmark is
  intentionally small and does not yet measure semantic-search retrieval,
  citations, latency, or all error/abstention paths.

## POC request flow

For “find patients with heart-related issues who stayed more than seven days
and give me their notes”:

1. Convert “more than seven days” into an explicit structured threshold (for
   example, `length_of_stay_hours > 168`).
2. Search admissions and their structured diagnosis records in SQLite using a
   defined set of heart-related diagnosis terms/codes.
3. Return the matched admission and patient IDs with the exact matched
   diagnosis and stay duration.
4. Retrieve notes only for those admission IDs, using direct ID lookup or
   Pinecone semantic retrieval filtered to that set.
5. Ask the LLM to summarize the returned notes and structured matches, citing
   their IDs. Do not provide the full CSVs as prompt context.

“Heart-related” needs a documented matching definition for repeatable
evaluation; broad natural-language matching can otherwise miss records or
include unrelated ones.
