# Dataset guide and prototype use cases

## What is in the folder

The CSVs are in `doctor_bot_dataset/` (filenames are lowercase). Its README
describes the patient, physician, and stay records as synthetic Synthea data
for one fictional Massachusetts hospital, covering 2021–2025. It says the
clinical notes are template-generated, not real clinical documentation. Treat
the data as a prototype/test corpus, not as evidence about real patients,
clinicians, or hospital operations.

| File | Rows | What it contains and how it can be used |
| --- | ---: | --- |
| `patients.csv` | 4,741 | Synthetic patient demographics, identifiers, first-admission insurance, and total stays in the window. |
| `physicians.csv` | 78 | Synthetic physician roster, department, hospital, and assigned admission count. |
| `admissions.csv` | 8,280 | Central stay table: 4,636 Emergency and 3,644 Inpatient stays, dates, reason, department, assigned physician, ICU, discharge status, readmission flag, and charges. |
| `admission_diagnoses.csv` | 8,945 | Diagnoses associated with stays, including SNOMED CT code and onset/resolution dates. |
| `admission_procedures.csv` | 24,553 | Stay procedures, procedure time, SNOMED CT code, reason, and cost. |
| `patient_conditions.csv` | 70,713 | Longitudinal patient condition/problem list with SNOMED CT code, onset, resolution, and status. |
| `medications.csv` | 283,756 | Medication history, including RxNorm code, product, generic name, dates, status, reason, dispenses, cost, and optional stay link. |
| `allergies.csv` | 5,137 | Patient allergy records with category, reaction, severity, and recorded date. |
| `clinical_notes.csv` | 27,755 | Synthetic notes linked to stays and patients, with note type/time, author, and generated note text. |
| `drug_lookup.csv` | 205 | Generic-drug lookup, RxNorm codes, example product, dataset usage counts, and an openFDA label query URL. |
| `medical_knowledge_base.csv` | 16,407 | MedQuAD question/answer records with topic, question type, answer, source, and source URL. |
| `kb_coverage_for_admission_reasons.csv` | 74 | Rule-based matches from admission reasons to knowledge-base topics, with a match score and coverage flag. |
| `data_dictionary.csv` | 59 | Column-level descriptions, origins, and notes about how data was produced. Use it as the authority for field definitions. |

## How the data connects

- `patient_id` connects the patient table to admissions, conditions,
  medications, allergies, diagnoses, procedures, and notes.
- `admission_id` connects a stay to its diagnoses, procedures, medications
  (when present), and notes.
- `physician_id` connects admissions and note authors to the physician roster.
- `generic_name` and RxNorm codes help connect medication records to
  `drug_lookup.csv`.
- SNOMED CT is a standardized clinical terminology used for coded conditions
  and procedures. RxNorm is a standardized terminology for clinical drugs and
  drug products. The code itself is an identifier, not a plain-language
  explanation; use an appropriate terminology service or verified mapping if
  an agent needs to expand a code.
- MedQuAD answers are reference material, not patient-specific chart data.
  Preserve and cite each answer's `source_url` when presenting it.

The inspected patient, admission, physician, note, diagnosis, procedure,
condition, medication, and allergy links had no orphan identifiers among
nonblank links. This confirms the basic joins in this snapshot; it does not
validate the clinical correctness or completeness of the records.

## Candidate scenarios

| Role | Scenario | Data and possible output | Important boundary |
| --- | --- | --- | --- |
| Hospital administrator | **Stay census and utilization** | Filter `admissions.csv` by date, department, admission type, ICU flag, and discharge status; report stay counts and length-of-stay/ICU-day summaries. | Department and other classifications are derived rules. Validate definitions before using operationally. |
| Hospital administrator | **Illustrative billing breakdown** | Show clinical charges, room charges, estimated bill, insurance-paid, and patient-paid fields by stay or aggregate. | Room rates are explicitly illustrative; total bill and payer shares are derived. Not for billing, reimbursement, or financial decisions. |
| Hospital administrator | **Physician roster/workload view** | Join physicians to admissions and summarize assigned stays by department and period. | Physicians are assigned round-robin within department rosters. `admissions_handled` is not a reliable measure of actual workload or clinical responsibility. |
| Hospital administrator | **Readmission/outcome review** | Explore the dataset's 30-day readmission flag, length of stay, transfers, and discharge outcomes as retrospective counts. | These flags/statuses are rule-derived and should not be presented as validated quality metrics or used to judge individuals. |
| Doctor (read-only assistant) | **Patient encounter briefing** | For a selected `patient_id` and stay, assemble demographics, stay timeline, diagnoses, procedures, conditions, medications, allergies, and relevant notes with file/record provenance. | Keep it read-only; surface missing or conflicting data and distinguish recorded facts from generated narrative. |
| Doctor (read-only assistant) | **Medication and allergy context** | Summarize recorded active/past medications and allergy category/reaction/severity before a clinician reviews the chart. | Medication-to-stay links are blank for 267,116 of 283,756 medication rows. Missing allergy reaction/severity is not evidence of no reaction or low risk. Never make prescribing decisions. |
| Doctor | **Stay timeline or note draft** | Order structured diagnoses/procedures/medications and notes by date; optionally draft a clinician-reviewed summary with references to source records. | Notes are synthetic, hurried, and partly template-generated. Do not treat their narrative detail as verified documentation or write back to a medical record. |
| Doctor / administrator | **Reference Q&A with sources** | Retrieve MedQuAD Q&A by topic/question type and return the answer with `source`, `source_url`, and a clear “general reference” label. | Source content is from roughly 2017–2019. It can be stale or irrelevant to an individual case; retrieval must not become autonomous diagnosis or treatment advice. |
| Project team | **Coverage and data-quality monitor** | Report uncovered admission reasons, missing fields, unmatched terms, and ambiguous code lookups before expanding an agent. | A coverage match is a simple word-based match, not proof that the knowledge base can answer the question safely. |

### Useful initial prototypes

1. **Admin utilization report**: a small, read-only query interface over stays,
   with date filters and explicit labels for derived fields.
2. **Clinician encounter briefing**: a patient/stay lookup that returns
   structured sections and source identifiers, without recommendations or
   chart write-back.
3. **Cited general-reference search**: a separate MedQuAD retrieval tool that
   returns source-linked general information and abstains when there is no
   relevant result.

Keep the administrative and clinical tools' permissions and data views
separate as the product requirements become clearer.

## Data-quality and interpretation notes

These are observations from the current CSV snapshot and its data dictionary:

- `medical_knowledge_base.csv` has 16,407 rows but only 12,133 distinct
  `kb_id` values; 2,491 IDs are reused. Do not use `kb_id` as a unique row or
  vector-store key. Assign a row-level key when ingesting, and retain the
  original `kb_id` as source metadata.
- The coverage table marks 72 of 74 admission reasons as covered, representing
  8,269 of 8,280 stays (99.87%) by its counts. The two uncovered reasons are
  Gunshot wound and Hypertriglyceridemia. Even a covered reason can be a poor
  semantic match.
- Only 16,640 of 283,756 medication rows have an `admission_id`; most rows
  cannot be attributed to a specific stay from this field.
- `resolved_date` is blank for 20,338 conditions; the dictionary describes
  conditions without a stop date as Active. Do not interpret an empty field
  outside that stated convention without validation.
- Allergy `reaction` and `severity` are blank in 2,878 of 5,137 rows.
  Procedure `reason` is blank in 11,791 of 24,553 rows.
- The data dictionary labels several fields `Derived` or `Illustrative`.
  Examples include departments, admission source, physician assignment,
  readmission flags, some stay lengths, and room charges. Preserve that
  provenance in reports and agent responses.
- The dictionary says childbirth and some stroke stay lengths use illustrative
  durations. These should not be treated as observed lengths of stay.
- The MedQuAD source material is CC BY 4.0, and the dataset README includes a
  license file. Attribute the material and keep source links when redisplaying
  or adapting answers.

Before connecting any future real hospital data or using an agent in care,
define access controls, audit logging, retention, privacy/security obligations,
clinical validation, human review, and an escalation/abstention policy.
