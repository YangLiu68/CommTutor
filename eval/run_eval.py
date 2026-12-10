"""Answer the evaluation questions with each tutor variant and record retrieval and grounding statistics.
Resumable: answers already in results/<variant>.jsonl are skipped.
  python eval/run_eval.py --variants llm_only plain_rag graph_rag full
  python eval/run_eval.py --dialogues"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from commtutor import llm                      # noqa: E402
from commtutor.memory import Learner            # noqa: E402
from commtutor.tutor import Config, Tutor, unsupported_numbers  # noqa: E402

VARIANTS = {
    "llm_only": Config(retrieval="none", reflect=False, memory=False),
    "plain_rag": Config(retrieval="plain", reflect=False, memory=False),
    "graph_rag": Config(retrieval="graph", reflect=False, memory=False),
    "full": Config(retrieval="graph", reflect=True, memory=False),
}
OUT = HERE / "results"


def load(path):
    """Read a JSON-lines file into a list of dicts, skipping blank lines."""
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def done_ids(path):
    """Return the ids already written to a results file (empty if it does not exist), so runs can resume."""
    return {r["id"] for r in load(path)} if path.exists() else set()


def retrieval_stats(q, res):
    """Compare the retrieved sources with the question's gold concepts and gold thesis sections.
    A gold section is found if a retrieved section is that section or one of its subsections (e.g. 3.2.1
    for 3.2). Returns the overall, concept and section recall and whether any gold source was found."""
    ids = [s["id"] for s in res["sources"]]
    notes = {i.split(":", 1)[1] for i in ids if i.startswith("note:")}
    secs = [i.split(":")[1] for i in ids if i.startswith("thesis:")]
    gold_c = q.get("gold_concepts", [])
    gold_s = q.get("gold_sections", [])
    hit_c = [c for c in gold_c if c in notes]
    hit_s = [g for g in gold_s if any(s == g or s.startswith(g + ".") for s in secs)]
    n_gold = len(gold_c) + len(gold_s)
    return {"gold_recall": (len(hit_c) + len(hit_s)) / n_gold if n_gold else None,
            "any_gold": bool(hit_c or hit_s) if n_gold else None,
            "concept_recall": len(hit_c) / len(gold_c) if gold_c else None,
            "section_recall": len(hit_s) / len(gold_s) if gold_s else None}


def summarize(q, res, variant):
    """Build the result row for one answer: the texts, sources, cost, citation count, numbers not found in
    the sources (None without retrieval) and the retrieval statistics."""
    ev = "\n".join(s["text"] for s in res["sources"])
    r = {"id": q["id"], "variant": variant, "category": q.get("category"), "lang": q.get("lang", "en"),
         "question": q["question"], "answer": res["answer"], "draft": res["draft"],
         "standalone": res["standalone"], "seeds": res["seeds"], "path": res["path"],
         "sources": [{"id": s["id"], "label": s["label"]} for s in res["sources"]],
         "issues": res["issues"], "wall_s": res["wall_s"], "llm_calls": res["llm_calls"],
         "output_tokens": res["output_tokens"], "prompt_tokens": res["prompt_tokens"],
         "n_citations": res["answer"].count("[S"),
         "unsupported_numbers": unsupported_numbers(res["answer"], ev) if res["sources"] else None}
    r.update(retrieval_stats(q, res))
    return r


def run_questions(tutor, questions, variants, limit=None):
    """Answer the questions not yet answered by each variant, each with a fresh non-persistent learner,
    and append the rows to results/<variant>.jsonl."""
    OUT.mkdir(exist_ok=True)
    for v in variants:
        path = OUT / f"{v}.jsonl"
        done = done_ids(path)
        todo = [q for q in questions if q["id"] not in done][:limit]
        print(f"[{v}] {len(done)} done, {len(todo)} to go", flush=True)
        for q in todo:
            t0 = time.time()
            res = tutor.ask(q["question"], Learner("eval", persist=False), VARIANTS[v])
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(summarize(q, res, v), ensure_ascii=False) + "\n")
            print(f"  {q['id']} {time.time() - t0:.1f}s", flush=True)


def run_dialogues(tutor, dialogues, limit=None):
    """Turn 1 is asked normally; turn 2 is a follow-up that only makes sense with the conversation.
    with_memory keeps the turn-1 history; no_memory answers turn 2 on its own."""
    OUT.mkdir(exist_ok=True)
    for mode in ("with_memory", "no_memory"):
        path = OUT / f"dialogue_{mode}.jsonl"
        done = done_ids(path)
        todo = [d for d in dialogues if d["id"] not in done][:limit]
        print(f"[dialogue {mode}] {len(done)} done, {len(todo)} to go", flush=True)
        for d in todo:
            lr = Learner("eval", persist=False)
            cfg = Config(retrieval="graph", reflect=True, memory=(mode == "with_memory"))
            first = tutor.ask(d["turns"][0], lr, Config(retrieval="graph", reflect=False, memory=True))
            if mode == "no_memory":
                lr = Learner("eval", persist=False)
            res = tutor.ask(d["turns"][1], lr, cfg)
            q = {"id": d["id"], "question": d["turns"][1], "category": "dialogue",
                 "gold_concepts": d.get("gold_concepts", []), "gold_sections": d.get("gold_sections", [])}
            row = summarize(q, res, f"dialogue_{mode}")
            row["turn1"] = d["turns"][0]
            row["turn1_answer"] = first["answer"]
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"  {d['id']} ok", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS))
    ap.add_argument("--dialogues", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--questions", default=str(HERE / "questions.jsonl"))
    a = ap.parse_args()
    tutor = Tutor()
    try:
        if a.dialogues:
            run_dialogues(tutor, load(HERE / "dialogues.jsonl"), a.limit)
        else:
            run_questions(tutor, load(a.questions), a.variants, a.limit)
    finally:
        llm.unload()
