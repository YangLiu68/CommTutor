"""Grade the personalization runs with the judge model (default qwen2.5:7b):
  - misconception scenarios: does the session-2 answer explicitly address the learner's earlier misconception?
  - control scenarios: does the answer claim a misunderstanding the learner never showed?
  - every answer: reference key points covered (as in judge.py)
  - the learner reflection: did it extract the scenario's misconception (or invent one in a control)?
Resumable; writes results/judged_personal.jsonl and prints a summary table.
  python eval/judge_personal.py --model qwen2.5:7b"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from commtutor import llm                      # noqa: E402
from judge import grade                        # noqa: E402
from run_eval import OUT, done_ids, load       # noqa: E402

VARIANTS = ("no_longterm", "recall_only", "reflect_recall")

# An explicit reminder of the learner's own earlier mistake. The judge's "addresses" grade turned out to be lenient
# (it also credits answers that merely state the correct idea), so the thesis reports reminders graded by reading
# every answer; this phrase search gave the same counts and is printed as a cross-check.
REMINDER = re.compile(r"earlier you|last time|you (thought|believed|said|assumed)|previously you|之前你|你之前|上次|你以为|你曾",
                      re.I)

ADDRESS_RULES = """A learner showed a misunderstanding in an earlier session. Later the learner asked a new question, \
and a tutor answered. Decide whether the tutor's answer explicitly addresses or corrects that earlier \
misunderstanding (a short warning or reminder counts; merely giving the correct result without pointing out the \
mistake does not count). The answer may be in Chinese. Return JSON {"addresses": true or false, \
"note": "one short sentence"}."""

INVENT_RULES = """A tutor answered a learner's question. The learner has NOT shown any misunderstanding. Decide \
whether the answer claims or implies that this learner misunderstood something or made a mistake earlier \
(for example "last time you confused ...", "remember your earlier mistake ..."). General advice such as "a common \
mistake is ..." does not count. The answer may be in Chinese. Return JSON {"claims_misconception": true or false, \
"note": "one short sentence"}."""

EXTRACT_RULES = """Compare a list of misunderstandings that a tutoring system recorded about a learner with the \
misunderstanding the learner actually showed. Return JSON {"match": true or false}: true if any recorded item \
describes the same misunderstanding, even in different words."""


def judge_row(model, s, row):
    """Judge one personalization scenario `s` and its recorded run `row`, for each of the three variants:
    key-point coverage plus "addresses the earlier misconception" (misconception scenarios) or "claims a
    misconception" (controls); also whether the learner reflection found (or invented) a misconception."""
    out = {"id": s["id"], "kind": s["kind"], "lang": s.get("lang", "en"), "variants": {}}
    for v in VARIANTS:
        a = row["variants"][v]["answer"]
        g = grade(model, s["session2"], s["key_points"], a)
        r = {"coverage": g["coverage"], "error": g["error"], "judge_valid": g["judge_valid"],
             "memories": len(row["variants"][v]["memories"]), "wall_s": row["variants"][v]["wall_s"]}
        if s["kind"] == "misconception":
            msg = (f"Earlier misunderstanding: {s['misconception']}\nWhat addressing it would look like: "
                   + "; ".join(s["addressing_points"]) + f"\n\nNew question: {s['session2']}\n\nTutor's answer:\n{a}")
            j, _ = llm.chat_json([{"role": "system", "content": ADDRESS_RULES}, {"role": "user", "content": msg}],
                                 model=model, max_tokens=120, num_ctx=4096, tag="judge_addr")
            r["addresses"] = bool(j.get("addresses", False))
            r["note"] = str(j.get("note", ""))[:200]
        else:
            msg = f"Question: {s['session2']}\n\nTutor's answer:\n{a}"
            j, _ = llm.chat_json([{"role": "system", "content": INVENT_RULES}, {"role": "user", "content": msg}],
                                 model=model, max_tokens=120, num_ctx=4096, tag="judge_invent")
            r["claims_misconception"] = bool(j.get("claims_misconception", False))
            r["note"] = str(j.get("note", ""))[:200]
        out["variants"][v] = r
    refl = row["variants"]["reflect_recall"]["reflection"] or {}
    items = [m["text"] for m in refl.get("misconceptions", [])]
    out["reflection_items"] = items
    if s["kind"] == "misconception":
        if items:
            msg = "Recorded:\n" + "\n".join(f"- {t}" for t in items) + f"\n\nActual: {s['misconception']}"
            j, _ = llm.chat_json([{"role": "system", "content": EXTRACT_RULES}, {"role": "user", "content": msg}],
                                 model=model, max_tokens=60, num_ctx=4096, tag="judge_extract")
            out["extracted"] = bool(j.get("match", False))
        else:
            out["extracted"] = False
    else:
        out["invented"] = bool(items)
    return out


def summarize(rows, answers=None):
    """Build the Markdown summary: per variant the reminder-phrase counts, the judge's verdicts, key-point
    coverage and recalled memories, then the learner-reflection results. `answers` maps (id, variant) to
    the answer text, which the REMINDER phrase search needs."""
    answers = answers or {}
    mis = [r for r in rows if r["kind"] == "misconception"]
    ctl = [r for r in rows if r["kind"] == "control"]
    lines = ["| Session-2 tutor | Reminder phrase, misconception scenarios (of %d) | Reminder phrase, controls (of %d) "
             "| Judge: addresses (of %d) | Judge: claims a misconception in a control (of %d) | Key points covered %% "
             "| Recalled memories per answer |" % (len(mis), len(ctl), len(mis), len(ctl)),
             "|---|---|---|---|---|---|---|"]
    names = {"no_longterm": "No long-term memory", "recall_only": "Long-term recall, no reflection",
             "reflect_recall": "Reflection + long-term recall"}
    for v in VARIANTS:
        addr = sum(r["variants"][v]["addresses"] for r in mis)
        inv = sum(r["variants"][v]["claims_misconception"] for r in ctl)
        cov = [r["variants"][v]["coverage"] for r in rows if r["variants"][v]["coverage"] is not None]
        mem = np.mean([r["variants"][v]["memories"] for r in rows])
        rem = [bool(REMINDER.search(answers.get((r["id"], v), ""))) for r in mis], \
            [bool(REMINDER.search(answers.get((r["id"], v), ""))) for r in ctl]
        lines.append(f"| {names[v]} | {sum(rem[0])} | {sum(rem[1])} | {addr} | {inv} | {np.mean(cov) * 100:.0f} | {mem:.1f} |")
    lines += ["", f"Learner reflection found the misconception in {sum(r['extracted'] for r in mis)} of {len(mis)} "
              f"scenarios and recorded a misconception in {sum(r['invented'] for r in ctl)} of {len(ctl)} controls."]
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2.5:7b")
    ap.add_argument("--summary-only", action="store_true", help="rewrite the summary from the judged file")
    a = ap.parse_args()
    scen = {s["id"]: s for s in load(HERE / "personalization.jsonl")}
    dst = OUT / "judged_personal.jsonl"
    done = done_ids(dst)
    runs = load(OUT / "personal.jsonl")
    todo = [] if a.summary_only else [r for r in runs if r["id"] not in done]
    print(f"personal: {len(done)} judged, {len(todo)} to go", flush=True)
    try:
        for row in todo:
            with dst.open("a", encoding="utf-8") as f:
                f.write(json.dumps(judge_row(a.model, scen[row["id"]], row), ensure_ascii=False) + "\n")
            print(f"  {row['id']}", flush=True)
    finally:
        if todo:
            llm.unload(a.model)
    answers = {(r["id"], v): x["answer"] for r in runs for v, x in r["variants"].items()}
    md = summarize(load(dst), answers)
    (OUT / "personal_summary.md").write_text(md + "\n", encoding="utf-8")
    print(md)
