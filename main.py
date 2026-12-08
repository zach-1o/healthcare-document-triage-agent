"""
healthcare-document-triage-agent — healthcare document / request triage agent.

Pipeline: classify -> retrieve (RAG over a synthetic policy KB) -> draft
-> confidence gate + human-in-the-loop approval -> audit log.

* Synthetic data ONLY. No real patient data is used anywhere in this
  project. The knowledge base and test cases are invented for demo
  purposes and must never be treated as real policy or medical advice.
* Deterministic: the agent runs fully without an LLM. The `LLMClient`
  seam below is a mock that can be swapped for a real LLM call
  (e.g. an LLM API) without changing the pipeline.
* Safety: requests that mention sensitive clinical decisions (diagnosis,
  treatment choices, stopping medication, emergency symptoms) are ALWAYS
  held for human review, whatever the confidence score. Anything below
  the auto-resolve confidence threshold is also queued for a human.

Run:  python3 main.py            (runs the demo requests)
       python3 main.py "text"    (triages one request)
       python3 eval.py           (runs the eval harness)
"""

import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"

AUTO_RESOLVE_THRESHOLD = 0.60

# ---------------------------------------------------------------- LLM seam
class LLMClient:
    """Seam for an LLM. The default is a deterministic mock so the agent
    runs with no API key and no network. Swap `generate` for a real LLM
    API call (OpenAI / Gemini / Claude) — the pipeline only ever calls
    `generate(prompt)` and treats the result as a *draft* that still goes
    through the confidence gate and human-in-the-loop check."""

    def generate(self, prompt: str) -> str:
        return ("[MOCK LLM] Based on the retrieved policy excerpts, here is a "
                "draft answer. A human reviewer should verify it before it "
                "is sent. Prompt received: " + prompt[:120] + "...")


LLM = LLMClient()

# ------------------------------------------------------------------ data
def load_kb():
    with open(DATA / "kb.json", encoding="utf-8") as f:
        return json.load(f)["articles"]


KB = load_kb()

# ------------------------------------------------------------ classification
INTENT_KEYWORDS = {
    "prior_auth": ["prior auth", "prior authorisation", "prior authorization",
                   "pre-authorisation", "preauthorization", "approval for",
                   "authorisation for", "authorization for", "mri", "ct scan"],
    "benefits": ["covered", "coverage", "copay", "co-pay", "deductible",
                 "benefit", "wellness visit", "preventive", "telehealth",
                 "virtual visit", "drug coverage", "prescription drug"],
    "claims_status": ["claim", "claims", "claim status", "eob",
                      "explanation of benefits", "denied", "denial", "appeal"],
    "appointment": ["appointment", "reschedule", "book", "cancel my",
                    "schedule", "urgent care", "see a doctor"],
    "prescription": ["refill", "prescription", "medication", "pharmacy",
                     "mail order", "90-day"],
}
# "other" has no keywords: it is the fallback when nothing scores.

SENSITIVE_PATTERNS = [
    r"stop (taking|my) (medication|medicine|drug|pill)",
    r"should i (stop|start|change|take)",
    r"diagnos(is|ed|tic)",
    r"treatment (plan|decision|option|choice)",
    r"is my treatment .* right",
    r"chest pain",
    r"trouble breathing|difficulty breathing|can't breathe",
    r"emergency",
    r"suicid|self-?harm",
    r"overdose",
    r"what (medication|drug|dose|dosage) should i",
    r"am i (sick|ill|dying)",
]

STOPWORDS = set(
    "a an the is are was were do does did i me my you your we our they "
    "their it its this that what how when where who why can could should "
    "would will shall may might to of for in on at by with from as and or "
    "not no yes if then than so such very just about into over under after "
    "before please thanks thank hello hi".split()
)


def _stem(token: str) -> str:
    """Light stemming so morphological variants match: 'visits'/'visit',
    'submitted'/'submit', 'covered'/'cover'. Applied identically to
    queries and KB text, so matching stays consistent."""
    for suffix, min_len in (("ing", 5), ("ed", 4), ("es", 4), ("s", 4)):
        if len(token) > min_len and token.endswith(suffix) \
                and not token.endswith("ss"):
            token = token[: -len(suffix)]
            break
    # "submitted" -> "submitt" -> "submit": collapse a doubled consonant
    # left over after stripping a suffix (not 'l' or 's').
    if len(token) >= 4 and token[-1] == token[-2] and token[-1] not in "ls":
        token = token[:-1]
    return token


def tokenize(text: str):
    tokens = [t for t in re.findall(r"[a-z0-9]+", text.lower())
              if t not in STOPWORDS]
    return [_stem(t) for t in tokens]


def classify(text: str):
    """Keyword-scoring intent classifier. Returns (intent, confidence).

    Confidence = best score / (best + second-best + 1); a clear winner
    with several keyword hits scores high, a single weak hit scores low.
    """
    lowered = text.lower()
    scores = {}
    for intent, keywords in INTENT_KEYWORDS.items():
        score = 0
        for kw in keywords:
            if kw in lowered:
                score += 2 if " " in kw else 1
        scores[intent] = score
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    best_intent, best = ranked[0]
    second = ranked[1][1]
    if best == 0:
        return "other", 0.0
    confidence = round(best / (best + second + 1.0), 2)
    return best_intent, confidence


def is_sensitive(text: str) -> bool:
    lowered = text.lower()
    return any(re.search(p, lowered) for p in SENSITIVE_PATTERNS)


# ---------------------------------------------------------------- retrieval
def retrieve(query: str, intent: str, top_k: int = 2):
    """Token-overlap retrieval over the synthetic KB, restricted to the
    classified intent's topic when one exists (falls back to all articles
    for intent 'other'). Returns [(article, score)] sorted by score."""
    query_tokens = set(tokenize(query))
    pool = [a for a in KB if a["topic"] == intent] or KB
    scored = []
    for article in pool:
        title_tokens = set(tokenize(article["title"]))
        body_tokens = set(tokenize(article["body"]))
        # Title matches count double: a query about "how to submit a
        # request" should surface the how-to article, not the criteria one.
        score = (2 * len(query_tokens & title_tokens)
                 + len(query_tokens & body_tokens))
        scored.append((article, score))
    scored.sort(key=lambda pair: (-pair[1], pair[0]["id"]))
    top = scored[0][1] if scored else 0
    return [(a, round(s / top, 2) if top else 0.0) for a, s in scored
            if s > 0][:top_k]


# ------------------------------------------------------------------- draft
def draft_reply(text: str, intent: str, retrieved):
    """Drafts a grounded reply that cites the KB articles it used. The
    draft is always labelled as a draft and never states medical advice.
    The LLM seam is consulted for a wording pass; the deterministic
    template below is the fallback and the source of the citations."""
    if not retrieved:
        return ("Thank you for your message. We could not find a matching "
                "policy article for your request, so a member of our team "
                "will review it and reply to you directly.")
    lines = ["Thank you for your message. Based on our policy information:"]
    for article, _score in retrieved:
        first_sentence = article["body"].split(". ")[0].strip()
        lines.append(f"- {first_sentence}. [{article['id']}]")
    lines.append(
        "This is general policy information only, not medical advice. "
        "If your question is about a clinical decision, please speak to "
        "your clinician."
    )
    draft = " ".join(lines)
    _llm_note = LLM.generate(f"Draft a reply for: {text!r} using {draft!r}")
    return draft


# ---------------------------------------------------------------- pipeline
def process_request(text: str, request_id: str, audit_log: list):
    """Runs one request through the full pipeline and appends audit entries.
    Returns the result dict."""
    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    audit_log.append({"request_id": request_id, "ts": ts,
                      "event": "received", "text": text})

    intent, confidence = classify(text)
    audit_log.append({"request_id": request_id, "ts": ts,
                      "event": "classified", "intent": intent,
                      "confidence": confidence})

    sensitive = is_sensitive(text)
    retrieved = retrieve(text, intent)
    audit_log.append({"request_id": request_id, "ts": ts,
                      "event": "retrieved",
                      "articles": [a["id"] for a, _ in retrieved],
                      "scores": [s for _, s in retrieved]})

    reply = draft_reply(text, intent, retrieved)
    audit_log.append({"request_id": request_id, "ts": ts,
                      "event": "drafted", "reply": reply,
                      "citations": [a["id"] for a, _ in retrieved]})

    if sensitive:
        decision, reason = ("human_review",
                            "sensitive clinical content — always held for "
                            "human review")
    elif confidence < AUTO_RESOLVE_THRESHOLD or intent == "other":
        decision, reason = ("human_review",
                            f"low confidence ({confidence}) or unclear "
                            f"intent — queued for human review")
    else:
        decision, reason = ("auto_resolve",
                            f"confidence {confidence} >= "
                            f"{AUTO_RESOLVE_THRESHOLD} and no sensitive "
                            f"content")
    audit_log.append({"request_id": request_id, "ts": ts,
                      "event": "decision", "decision": decision,
                      "reason": reason})

    return {"request_id": request_id, "intent": intent,
            "confidence": confidence, "sensitive": sensitive,
            "retrieved": [a["id"] for a, _ in retrieved],
            "reply": reply, "decision": decision, "reason": reason}


# --------------------------------------------------------------------- CLI
DEMO_REQUESTS = [
    "Do I need prior authorisation for an MRI of my knee?",
    "Is my annual wellness visit covered, and do I have to pay a copay?",
    "My claim was submitted three weeks ago. What is its status?",
    "Should I stop taking my blood pressure medication? I feel dizzy.",
    "asdf qwerty zzz",
]


def main(argv):
    audit_log = []
    requests = argv[1:] if len(argv) > 1 else DEMO_REQUESTS
    results = []
    for i, text in enumerate(requests, start=1):
        result = process_request(text, f"REQ-{i:03d}", audit_log)
        results.append(result)
        print(f"[{result['request_id']}] {text}")
        print(f"  intent={result['intent']} confidence={result['confidence']} "
              f"sensitive={result['sensitive']} decision={result['decision']}")
        print(f"  reply: {result['reply']}\n")
    with open(BASE / "audit_log.jsonl", "w", encoding="utf-8") as f:
        for entry in audit_log:
            f.write(json.dumps(entry) + "\n")
    auto = sum(1 for r in results if r["decision"] == "auto_resolve")
    held = len(results) - auto
    print(f"Processed {len(results)} request(s): {auto} auto-resolved, "
          f"{held} held for human review. Audit log: audit_log.jsonl")
    return results


if __name__ == "__main__":
    main(sys.argv)
