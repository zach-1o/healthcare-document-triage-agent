# healthcare-document-triage-agent

A healthcare AI agent for clinical / admin document triage, built for an
application to Optum (UnitedHealth Group) — Associate AI or ML Engineer.

**Synthetic data only.** The knowledge base (`data/kb.json`) and the test
cases (`data/gold.json`) are entirely invented policy text. No real patient
data is used anywhere in this project, and nothing here is real policy or
medical advice.

## What it does

An incoming document or member request goes through four stages:

1. **Classify** — keyword-scoring intent classifier: `prior_auth`,
   `benefits`, `claims_status`, `appointment`, `prescription`, or `other`,
   with a confidence score.
2. **Retrieve** — RAG over a small synthetic health-policy knowledge base
   (8 articles: prior-auth criteria, benefits summaries, claims processing,
   appointments, refills, telehealth). Title matches count double; light
   stemming (`visits`/`visit`, `submitted`/`submit`) keeps matching robust.
3. **Draft** — a grounded reply that cites the KB articles it used
   (`[KB-01]` …) and is labelled as general policy information, never
   medical advice.
4. **Gate** — a confidence gate plus human-in-the-loop approval:
   - Auto-resolve only when confidence ≥ 0.60 and nothing sensitive was
     detected.
   - Anything uncertain, unclear, or low-confidence goes to a human
     approval queue.
   - Any request mentioning a sensitive clinical decision — diagnosis,
     treatment choices, stopping medication, emergency symptoms — is
     **always** held for human review, whatever the confidence score.
   - Every step is written to a full audit log (`audit_log.jsonl`):
     `received → classified → retrieved → drafted → decision`, with the
     decision reason recorded.

## LLM seam

`LLMClient.generate(prompt)` in `main.py` is a deterministic mock, so the
agent runs with no API key and no network. Swap it for a real LLM API call
(OpenAI / Gemini / Claude) without changing the pipeline — the LLM output
is only ever a draft wording pass; the deterministic template supplies the
citations, and the confidence gate and human-in-the-loop check still apply.

## Run

```bash
python3 main.py                 # demo: triages 5 sample requests
python3 main.py "Do I need prior authorisation for an MRI?"
python3 eval.py                 # eval harness — 34 checks, all must pass
```

Stdlib only — no dependencies.

## Eval harness

`eval.py` runs the 12 gold cases in `data/gold.json` and checks 34 things:

- intent classification against the gold intent (8 cases)
- retrieval returns the gold KB article as the top hit (8 cases)
- replies cite the KB sources they use (8 cases)
- low-confidence / gibberish input is queued, never auto-resolved
- all 3 sensitive clinical cases are held for human review
- a clear high-confidence routine case auto-resolves
- audit log complete (5 events per request) and every decision has a reason
- KB is synthetic-only (8 articles, no patient data)
- LLM seam returns a draft string (mock, swappable)
- sensitive detector flags medication-stop and emergency text

```
34/34 checks passed.
```

## Files

| File | Purpose |
| --- | --- |
| `main.py` | Pipeline: classify → retrieve → draft → gate → audit |
| `eval.py` | Eval harness (34 checks) |
| `data/kb.json` | 8 synthetic policy articles (KB-01 … KB-08) |
| `data/gold.json` | 12 gold test cases (incl. sensitive + low-confidence) |
| `audit_log.jsonl` | Generated audit log from the last `main.py` run |

## Mapping to the Optum posting

- LLMs, prompt engineering, RAG, embeddings, vector DBs → retrieval +
  grounded drafting over the KB (vector-DB-ready seam; token-overlap
  retrieval stands in for embedding search with no dependencies)
- AI agents integrated with enterprise apps/APIs/databases → the
  classify → retrieve → draft → gate agent graph
- Full AI solution lifecycle incl. evaluation → `eval.py` harness
- Lightweight evaluation frameworks and metrics → gold set + pass rate
- Guardrails, observability, human-in-the-loop → sensitive-content hold,
  confidence gate, audit log
- Python backend services and REST APIs, Git, automated testing, CI/CD →
  stdlib Python, testable modules, eval as the test gate
