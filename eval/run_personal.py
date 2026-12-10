"""Personalization across sessions. In session 1 a simulated learner reveals a misconception (or, in control
scenarios, shows correct understanding); session 2 happens three days later with no conversation history and
asks a related question. Three tutors answer session 2 from the same session-1 state:
  no_longterm      learner profile only (concepts seen), no long-term recall
  recall_only      long-term recall of raw episodes, no learner reflection
  reflect_recall   learner reflection at the end of session 1 + long-term recall (the complete system)
Resumable; writes results/personal.jsonl.
  python eval/run_personal.py"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from commtutor import llm                       # noqa: E402
from commtutor.memory import DAY, Learner       # noqa: E402
from commtutor.tutor import Config, Tutor       # noqa: E402
from run_eval import OUT, done_ids, load        # noqa: E402

SESSION1 = Config(retrieval="graph", reflect=False, memory=True, longterm=True)
GAP = 3 * DAY


def session2(tutor, learner, question, variant):
    """Answer the session-2 question as one variant, on a copy of the session-1 learner moved GAP into the
    past; only reflect_recall reflects at the end of session 1. Returns (ask() result, reflection or None)."""
    lr = copy.deepcopy(learner)
    reflection = None
    if variant == "reflect_recall":
        reflection = tutor.end_session(lr, Config())
    else:
        lr.new_session()
    lr.shift_time(GAP)
    cfg = Config(retrieval="graph", reflect=True, memory=True, longterm=(variant != "no_longterm"))
    res = tutor.ask(question, lr, cfg)
    return res, reflection


def main(limit=None):
    """Run session 1 of each pending scenario once, then session 2 with each of the three variants from that
    same state, and append one row per scenario to results/personal.jsonl."""
    tutor = Tutor()
    path = OUT / "personal.jsonl"
    done = done_ids(path)
    scen = [s for s in load(HERE / "personalization.jsonl") if s["id"] not in done][:limit]
    print(f"[personal] {len(done)} done, {len(scen)} to go", flush=True)
    for s in scen:
        t0 = time.time()
        lr = Learner(f"eval-{s['id']}", persist=False)
        s1 = [tutor.ask(m, lr, SESSION1) for m in s["session1"]]
        row = {"id": s["id"], "kind": s["kind"], "lang": s.get("lang", "en"), "concept": s.get("concept"),
               "session1": [{"q": m, "a": r["answer"]} for m, r in zip(s["session1"], s1)], "variants": {}}
        for v in ("no_longterm", "recall_only", "reflect_recall"):
            res, refl = session2(tutor, lr, s["session2"], v)
            row["variants"][v] = {"answer": res["answer"], "draft": res["draft"], "memories": res["memories"],
                                  "reflection": refl, "standalone": res["standalone"], "path": res["path"],
                                  "sources": [x["id"] for x in res["sources"]], "wall_s": res["wall_s"],
                                  "llm_calls": res["llm_calls"], "calls": res["calls"]}
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"  {s['id']} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    try:
        main(a.limit)
    finally:
        llm.unload()
