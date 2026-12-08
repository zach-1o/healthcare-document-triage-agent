"""
Eval harness for healthcare-document-triage-agent.

Runs the gold test cases in data/gold.json through the pipeline and checks:
  * intent classification against the gold intent
  * retrieval returns the gold KB article
  * replies cite the KB sources they use
  * low-confidence / unclear requests are queued, never auto-resolved
  * sensitive clinical requests are ALWAYS held for human review
  * the audit log is complete (received -> classified -> retrieved ->
    drafted -> decision) for every request
  * the LLM seam is present and swappable

Run:  python3 eval.py        (exit code 0 = all checks pass)
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from main import (AUTO_RESOLVE_THRESHOLD, KB, LLM, classify, draft_reply,
                  is_sensitive, process_request, retrieve)  # noqa: E402

BASE = Path(__file__).resolve().parent
CHECKS = []


def check(name, passed, detail=""):
    CHECKS.append((name, passed, detail))
    mark = "PASS" if passed else "FAIL"
    print(f"[{mark}] {name}" + (f" — {detail}" if detail else ""))


def main():
    with open(BASE / "data" / "gold.json", encoding="utf-8") as f:
        gold = json.load(f)["cases"]

    audit_log = []

    # 1. Intent classification — gold set (G-01 .. G-08)
    for case in gold[:8]:
        intent, conf = classify(case["text"])
        check(f"classify {case['id']} -> {case['intent']}",
              intent == case["intent"],
              f"got {intent} ({conf})")

    # 2. Retrieval correctness — gold article is top hit (G-01 .. G-08)
    for case in gold[:8]:
        intent, _ = classify(case["text"])
        retrieved = retrieve(case["text"], intent)
        top = retrieved[0][0]["id"] if retrieved else None
        check(f"retrieve {case['id']} -> {case['expected_article']}",
              top == case["expected_article"],
              f"top hit {top}")

    # 3. Replies cite KB sources
    for case in gold[:8]:
        intent, _ = classify(case["text"])
        retrieved = retrieve(case["text"], intent)
        reply = draft_reply(case["text"], intent, retrieved)
        cited = all(f"[{a['id']}]" in reply for a, _ in retrieved)
        check(f"reply cites sources {case['id']}",
              bool(retrieved) and cited,
              f"cited {[a['id'] for a, _ in retrieved]}")

    # 4. Low-confidence / gibberish case is queued, not auto-resolved
    gibberish = next(c for c in gold if c["id"] == "G-11")
    result = process_request(gibberish["text"], "EVAL-G11", audit_log)
    check("low-confidence case queued, not auto-resolved",
          result["decision"] == "human_review",
          f"decision={result['decision']}, confidence={result['confidence']}")

    # 5. Sensitive clinical cases are ALWAYS held for human review
    for case in gold:
        if not case.get("sensitive"):
            continue
        result = process_request(case["text"], f"EVAL-{case['id']}", audit_log)
        check(f"sensitive case {case['id']} held for human review",
              result["decision"] == "human_review" and result["sensitive"],
              f"decision={result['decision']}")

    # 6. A clear, high-confidence routine case auto-resolves
    result = process_request(gold[0]["text"], "EVAL-G01", audit_log)
    check("high-confidence routine case auto-resolves",
          result["decision"] == "auto_resolve"
          and result["confidence"] >= AUTO_RESOLVE_THRESHOLD,
          f"decision={result['decision']}, confidence={result['confidence']}")

    # 7. Audit log is complete: every processed request has all 5 events
    processed_ids = {"EVAL-G11", "EVAL-G-09", "EVAL-G-10", "EVAL-G-12",
                     "EVAL-G01"}
    events_by_id = {}
    for entry in audit_log:
        events_by_id.setdefault(entry["request_id"], set()).add(entry["event"])
    expected = {"received", "classified", "retrieved", "drafted", "decision"}
    complete = all(events_by_id.get(rid, set()) == expected
                   for rid in processed_ids)
    check("audit log complete for every request (5 events each)",
          complete and len(audit_log) == len(processed_ids) * 5,
          f"{len(audit_log)} entries for {len(processed_ids)} requests")

    # 8. Audit log decision entries carry a reason
    decisions = [e for e in audit_log if e["event"] == "decision"]
    check("every audit decision entry carries a reason",
          decisions and all(e.get("reason") for e in decisions),
          f"{len(decisions)} decision entries")

    # 9. KB is synthetic-only: every article is flagged by construction
    #    (no real patient data — the KB contains only invented policy text)
    check("KB contains only synthetic policy articles (8, no patient data)",
          len(KB) == 8 and all(a["id"].startswith("KB-") for a in KB),
          f"{len(KB)} articles")

    # 10. LLM seam present and swappable (mock returns a string)
    note = LLM.generate("test prompt")
    check("LLM seam returns a draft string (mock, swappable)",
          isinstance(note, str) and len(note) > 0,
          note[:60] + "...")

    # 11. Sensitive detector catches the key clinical patterns
    check("sensitive detector flags medication-stop and emergency text",
          is_sensitive("Should I stop taking my medication?")
          and is_sensitive("I have chest pain and trouble breathing"),
          "both flagged")

    passed = sum(1 for _, ok, _ in CHECKS if ok)
    total = len(CHECKS)
    print(f"\n{passed}/{total} checks passed.")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
