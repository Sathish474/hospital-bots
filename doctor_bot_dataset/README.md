# Synthetica General Hospital: doctor & admin support-bot dataset

Synthetic data for a RAG + tool-calling app. **No real patients.** All patient, physician and visit records are simulated.

| File | Rows | Use in the app |
|---|---|---|
| admissions.csv | 8,280 stays (2021–2025): 4,636 ED visits, 3,644 inpatient | Tools: admin queries (bed-days, bills, readmissions, departments), patient lookups |
| patients.csv | 4,741 | Tool: patient profile |
| physicians.csv | 78 (6 per department) | Tool: workload / roster |
| admission_diagnoses.csv | 8,945 | Tool: diagnoses per stay |
| admission_procedures.csv | 24,553 | Tool: procedures + cost per stay |
| patient_conditions.csv | 70,713 | Tool: problem list / history |
| medications.csv | 283,756 | Tool: current & past meds; admission_id set if given during a stay |
| allergies.csv | 5,137 | Tool: allergy check before suggesting a drug |
| clinical_notes.csv | 27,755 notes | RAG over unstructured text: ED notes, H&Ps, daily progress notes, op/delivery notes, ICU transfer, discharge & death summaries |
| drug_lookup.csv | 205 drugs | Bridge to the live openFDA label tool (query URL per drug) |
| medical_knowledge_base.csv | 16,407 Q&A on 5,126 topics | RAG corpus (NIH answers, with source URLs to cite) |
| kb_coverage_for_admission_reasons.csv | 74 reasons | Which admission reasons the RAG corpus covers (99.9% of stays) |
| data_dictionary.csv | 59 | Every column: origin (Synthea / MedQuAD / openFDA / Derived / Illustrative / Dummy) and how it was made |

Join keys: `patient_id` (P00001…), `admission_id` (ADM000001…), `physician_id` (DR0001…), `generic_name` (meds ↔ drug_lookup).

## Sources and licences
- **Synthea™** (The MITRE Corporation, Apache-2.0): synthetic patients for Massachusetts, 11,564 simulated people, seed 2026. Hospital stays, diagnoses, procedures, meds, allergies, payers and claim costs come from it.
- **MedQuAD** (Ben Abacha & Demner-Fushman, 2019, CC BY 4.0): Q&A pairs from NIH sites (MedlinePlus, GARD, GHR, NIDDK, NINDS, NHLBI, NCI, CDC, NIHSeniorHealth). Credit the source and keep `source_url` in answers. Note: the text dates from around 2017–2019.
- **openFDA drug label API** (U.S. FDA, public domain): not copied into a file. The app calls it live using `drug_lookup.openfda_label_query`.

## What is inferred or illustrative (also flagged in data_dictionary.csv)
- Stays: back-to-back Synthea encounters (ED → ward → ICU) are merged into one stay. ED visits over 24 h count as inpatient.
- Childbirth: Synthea logs births as 1-hour encounters, so length of stay was set to an illustrative 36–60 h (vaginal) or 72–96 h (caesarean). See `los_basis`.
- Bill = Synthea clinical charges + **illustrative** room & board ($1,800/day ward, $4,500/day ICU). The insurer's share uses Synthea's coverage ratio.
- Departments, admission source and the 30-day readmission flag are rule-based.
- One fictional hospital. Physicians are synthetic names on a department roster.
- Strokes treated with tPA + thrombectomy get an illustrative 3–5 day stay. ED cases that need a trauma, burn or higher-level centre are marked "Transferred to another hospital".
- **Clinical notes** are synthetic and generated from rules and templates (no AI model), written in a hurried doctor style. Every fact in them comes from the stay's record:
  - diagnoses, procedures and their timing
  - meds given and prescribed, home meds, allergies, history, social history
  - ICU stay, intubation, pressors, dialysis, outcome

  Vitals and labs are the Synthea values recorded during the stay when they are clinically plausible (Synthea's raw inpatient labs are partly random), otherwise condition-typical values. Exam wording and narrative detail come from condition-specific templates.
