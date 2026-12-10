"""Retrieval-only comparison (no answer generation): how often each retrieval mode finds the reference notes and
thesis sections. Uses the standalone English queries recorded by run_eval.py, so Chinese questions and follow-ups
are searched exactly as the tutor searched them. Also varies the aggregation strength of the concept vectors.
  python eval/retrieval_ablation.py            # writes results/retrieval_ablation.{md,json}"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from commtutor import llm                       # noqa: E402
from commtutor.tutor import Tutor               # noqa: E402
from run_eval import OUT, load, retrieval_stats  # noqa: E402

RNG = np.random.default_rng(0)


def ci(x, n=5000):
    """Mean of x with a 95% percentile bootstrap interval from n resamples; returns (mean, low, high)."""
    x = np.asarray(x, dtype=float)
    boots = x[RNG.integers(0, len(x), (n, len(x)))].mean(axis=1)
    return float(x.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def cases():
    """Build the test cases: every question and follow-up with the standalone query the tutor used (from
    graph_rag.jsonl and dialogue_with_memory.jsonl); cases without gold sources are dropped."""
    qs = {q["id"]: q for q in load(HERE / "questions.jsonl")}
    ds = {d["id"]: d for d in load(HERE / "dialogues.jsonl")}
    rows = []
    for r in load(OUT / "graph_rag.jsonl"):
        rows.append({**qs[r["id"]], "query": r["standalone"]})
    for r in load(OUT / "dialogue_with_memory.jsonl"):
        d = ds[r["id"]]
        rows.append({"id": d["id"], "category": "dialogue", "question": d["turns"][1], "query": r["standalone"],
                     "gold_concepts": d.get("gold_concepts", []), "gold_sections": d.get("gold_sections", [])})
    return [r for r in rows if r.get("gold_concepts") or r.get("gold_sections")]


def run(tutor, rows, mode):
    """Retrieve 6 passages per case with one mode ("plain", "graph", "aggregate" or "rank") and return the
    retrieval statistics of every case."""
    out = []
    for q in rows:
        if mode == "plain":
            chunks, _ = tutor.retriever.search(q["query"], k=6)
        else:
            # mode -> search_graph's aggregate argument: graph=False, aggregate=True, rank="rank"
            chunks, _ = tutor.retriever.search_graph(q["query"], k=6, aggregate={"graph": False, "aggregate": True,
                                                                                  "rank": "rank"}[mode])
        st = retrieval_stats(q, {"sources": [{"id": c.id} for c in chunks]})
        out.append({"id": q["id"], "category": q["category"], **st})
    return out


def main():
    """Score every retrieval mode and aggregation setting, compare each with Graph RAG question by question,
    and write results/retrieval_ablation.md and .json."""
    tutor = Tutor()
    rows = cases()
    g, r = tutor.graph, tutor.retriever
    ids = r.concept_ids
    pos = {c.id: i for i, c in enumerate(tutor.chunks)}
    # the input feature of each concept is the embedding of its own note
    feats = np.stack([r.emb[pos[f"note:{k}"]] for k in ids])
    res = {}
    for name, mode in [("Plain RAG", "plain"), ("Graph RAG", "graph")]:
        res[name] = run(tutor, rows, mode)
    # aggregation strength: alpha = 1 keeps each concept's own note vector (no aggregation)
    for alpha, hops in [(1.0, 0), (0.8, 2), (0.5, 1), (0.5, 2), (0.3, 2)]:
        r.concept_agg = feats / np.linalg.norm(feats, axis=1, keepdims=True) if hops == 0 else g.aggregate(feats, alpha, hops)
        res[f"Graph RAG, concepts chosen by concept vectors (alpha={alpha}, hops={hops})"] = run(tutor, rows, "aggregate")
        res[f"Graph RAG, concept vectors order prerequisites and passages (alpha={alpha}, hops={hops})"] = run(tutor, rows, "rank")
    # restore the default aggregation (alpha=0.5, hops=2)
    r.concept_agg = g.aggregate(feats)
    base = {x["id"]: x["gold_recall"] for x in res["Graph RAG"]}
    md = ["| Retrieval | Gold sources found % (all 64) | Questions (52) | Follow-ups (12) | "
          "Any gold source % | vs Graph RAG (paired, points) |", "|---|---|---|---|---|---|"]
    summary = {}
    for name, rs in res.items():
        allr = ci([x["gold_recall"] for x in rs])
        qn = np.mean([x["gold_recall"] for x in rs if x["category"] != "dialogue"])
        dn = np.mean([x["gold_recall"] for x in rs if x["category"] == "dialogue"])
        anyg = np.mean([x["any_gold"] for x in rs])
        diff = ci([x["gold_recall"] - base[x["id"]] for x in rs])
        summary[name] = {"gold_recall": allr, "questions": qn, "followups": dn, "any_gold": anyg, "vs_graph": diff}
        md.append(f"| {name} | {allr[0]*100:.0f} [{allr[1]*100:.0f}, {allr[2]*100:.0f}] | {qn*100:.0f} | {dn*100:.0f} | "
                  f"{anyg*100:.0f} | {diff[0]*100:+.1f} [{diff[1]*100:+.1f}, {diff[2]*100:+.1f}] |")
    (OUT / "retrieval_ablation.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (OUT / "retrieval_ablation.json").write_text(json.dumps({"summary": summary, "rows": res}, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    try:
        main()
    finally:
        llm.unload()
