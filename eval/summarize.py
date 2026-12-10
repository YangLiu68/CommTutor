"""Aggregate the judged results into results/summary.md and results/summary.json:
per-variant means with 95% bootstrap intervals, and paired differences between variants."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from run_eval import OUT, load  # noqa: E402

ORDER = ["llm_only", "plain_rag", "graph_rag", "full"]
NAMES = {"llm_only": "LLM only", "plain_rag": "Plain RAG", "graph_rag": "Graph RAG",
         "full": "Graph RAG + self-check", "dialogue_no_memory": "Follow-up, no memory",
         "dialogue_with_memory": "Follow-up, with memory"}
RNG = np.random.default_rng(0)


def ci(x, n=5000):
    """Mean of the non-None values with a 95% percentile bootstrap interval from n resamples.
    Returns (mean, low, high), or (None, None, None) if there are no values."""
    x = np.asarray([v for v in x if v is not None], dtype=float)
    if len(x) == 0:
        return None, None, None
    # n resamples with replacement (an n x len(x) matrix of random indices), one mean per resample
    boots = x[RNG.integers(0, len(x), (n, len(x)))].mean(axis=1)
    return float(x.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def fmt(m, lo, hi, pct=True, signed=False):
    """Format a (mean, low, high) triple as "m [lo, hi]", in percent unless pct is False; signed adds +/-."""
    if m is None:
        return "–"
    f = (lambda v: f"{v * 100:+.0f}" if signed else f"{v * 100:.0f}") if pct else (lambda v: f"{v:.2f}")
    return f"{f(m)} [{f(lo)}, {f(hi)}]"


def paired(a, b, key):
    """Paired difference b - a of `key` over the question ids that both runs scored, with a bootstrap
    interval. Pairing removes the variation between questions. Returns (mean, low, high, n)."""
    ra = {r["id"]: r[key] for r in a if r.get(key) is not None}
    rb = {r["id"]: r[key] for r in b if r.get(key) is not None}
    ids = sorted(set(ra) & set(rb))
    return ci([float(rb[i]) - float(ra[i]) for i in ids]) + (len(ids),)


def main():
    """Load every results/judged_*.jsonl and write the per-variant table, the paired comparisons and the
    coverage by question category to results/summary.md and results/summary.json."""
    data = {}
    for p in sorted(OUT.glob("judged_*.jsonl")):
        data[p.stem.replace("judged_", "")] = load(p)
    if not data:
        print("no judged results yet")
        return
    rows, summary = [], {}
    for v in [k for k in ORDER if k in data] + [k for k in data if k not in ORDER]:
        rs = data[v]
        cov = ci([r["coverage"] for r in rs])
        err = ci([float(r["error"]) for r in rs])
        rec = ci([r.get("gold_recall") for r in rs])
        num = ci([float(bool(r["unsupported_numbers"])) for r in rs if r.get("unsupported_numbers") is not None])
        lat = float(np.mean([r["wall_s"] for r in rs]))
        calls = float(np.mean([r["llm_calls"] for r in rs]))
        summary[v] = {"n": len(rs), "coverage": cov, "error_rate": err, "gold_recall": rec,
                      "answers_with_unsupported_numbers": num, "latency_s": lat, "llm_calls": calls,
                      "judge_valid": sum(bool(r["judge_valid"]) for r in rs)}
        rows.append(f"| {NAMES.get(v, v)} | {len(rs)} | {fmt(*cov)} | {fmt(*err)} | {fmt(*rec)} | {fmt(*num)} | "
                    f"{lat:.1f} | {calls:.1f} |")
    md = ["| Variant | n | Key-point coverage % | Answers with an error % | Gold source retrieved % | "
          "Answers with an unsupported number % | Time per answer (s) | Model calls |",
          "|---|---|---|---|---|---|---|---|"] + rows
    comps = [("plain_rag", "llm_only"), ("graph_rag", "llm_only"), ("graph_rag", "plain_rag"),
             ("full", "graph_rag"), ("full", "llm_only"), ("dialogue_with_memory", "dialogue_no_memory")]
    md += ["", "Paired differences (B minus A, same questions, 95% bootstrap interval, percentage points):", "",
           "| B vs A | n | Coverage | Error | Gold source retrieved |", "|---|---|---|---|---|"]
    summary["paired"] = {}
    for b, a in comps:
        if a in data and b in data:
            c = paired(data[a], data[b], "coverage")
            e = paired([{**r, "e": float(r["error"])} for r in data[a]], [{**r, "e": float(r["error"])} for r in data[b]], "e")
            g = paired(data[a], data[b], "gold_recall")
            summary["paired"][f"{b} - {a}"] = {"coverage": c, "error": e, "gold_recall": g}
            md.append(f"| {NAMES[b]} vs {NAMES[a]} | {c[3]} | {fmt(*c[:3], signed=True)} | {fmt(*e[:3], signed=True)} | "
                      f"{fmt(*g[:3], signed=True)} |")
    cats = sorted({r["category"] for rs in data.values() for r in rs if r.get("category") and r["category"] != "dialogue"})
    if cats:
        md += ["", "Key-point coverage % by category:", "", "| Variant | " + " | ".join(cats) + " |",
               "|---|" + "---|" * len(cats)]
        for v in [k for k in ORDER if k in data]:
            cells = []
            for c in cats:
                xs = [r["coverage"] for r in data[v] if r["category"] == c and r["coverage"] is not None]
                cells.append(f"{np.mean(xs) * 100:.0f} (n={len(xs)})" if xs else "–")
            md.append(f"| {NAMES[v]} | " + " | ".join(cells) + " |")
    (OUT / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
