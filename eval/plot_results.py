"""Figure for the report: key-point coverage and error rate per variant with 95% bootstrap intervals.
  python eval/plot_results.py <out.pdf> [--zh]     (--zh: Chinese labels, for the Chinese translation)"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
ZH = "--zh" in sys.argv
ARGS = [a for a in sys.argv[1:] if a != "--zh"]
# per-variant means and 95% intervals written by summarize.py
S = json.loads((HERE / "results" / "summary.json").read_text())
ROWS = [("llm_only", "LLM only"), ("plain_rag", "Plain RAG"), ("graph_rag", "Graph RAG"),
        ("full", "Graph RAG + self-check")]
if ZH:
    ROWS = [(k, n) for (k, _), n in zip(ROWS, ("仅 LLM", "普通 RAG", "图 RAG", "图 RAG + 自检"))]
INK, MUTED, MARK = "#1d2330", "#5d6675", "#2457c5"

plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": INK})
if ZH:
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Hiragino Sans GB", "STHeiti"]})
# two panels with a shared y axis (one row per variant): key-point coverage and factual-error rate
fig, axes = plt.subplots(1, 2, figsize=(6.2, 1.9), sharey=True)
TITLES = ("要点覆盖率（%）", "含事实错误的回答（%）") if ZH else ("Key points covered (%)", "Answers with a factual error (%)")
for ax, key, title in [(axes[0], "coverage", TITLES[0]), (axes[1], "error_rate", TITLES[1])]:
    for y, (v, _) in enumerate(ROWS):
        # interval as a line, mean as a dot, the mean's value printed right of the interval
        m, lo, hi = (100 * x for x in S[v][key])
        ax.plot([lo, hi], [y, y], color=MARK, lw=1.6, solid_capstyle="round")
        ax.plot(m, y, "o", color=MARK, ms=5, mec="white", mew=1.2)
        ax.annotate(f"{m:.0f}", (hi, y), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8,
                    color=MUTED)
    ax.set_title(title, fontsize=9, color=INK, loc="left")
    ax.set_xlim(0, 100 if key == "coverage" else 50)
    ax.grid(axis="x", color="#dde1e7", lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
axes[0].set_yticks(range(len(ROWS)), [n for _, n in ROWS])
axes[0].invert_yaxis()
fig.tight_layout(w_pad=1.5)
# save to the path given on the command line, or to results/eval_main.pdf
fig.savefig(ARGS[0] if ARGS else HERE / "results" / "eval_main.pdf")
