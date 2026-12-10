"""Grade every recorded answer against the reference key points with a separate local model (default
qwen2.5:7b, a different model from the tutor's). Resumable; writes results/judged_<variant>.jsonl.
  python eval/judge.py --model qwen2.5:7b"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from commtutor import llm                      # noqa: E402
from run_eval import OUT, done_ids, load        # noqa: E402

RULES = """You grade a tutor's answer to a student's question against reference key points written by a teacher.
For each key point, decide whether the answer states it: the same meaning counts, in any wording or language
(the answer may be in Chinese while the key points are in English). Ignore source tags like [S1].
Also decide whether the answer contains a clear factual error: a statement that contradicts the key points
or standard textbook knowledge of wireless communication or reinforcement learning.
Return JSON: {"covered": [true or false for each key point, in order], "error": true or false,
"error_note": "one short sentence, empty if no error"}"""


def grade(model, question, points, answer):
    """Grade one answer against its reference key points with the judge model.
    Returns the per-point covered flags, the coverage fraction (None if the verdict does not have one flag
    per key point), judge_valid, and whether the answer contains a factual error (with a short note)."""
    msg = (f"Question: {question}\n\nKey points:\n" + "\n".join(f"{i}. {p}" for i, p in enumerate(points, 1))
           + f"\n\nAnswer to grade:\n{answer}")
    # a 4k context fits every graded answer and keeps the 7B judge's memory lower on a shared laptop
    out, st = llm.chat_json([{"role": "system", "content": RULES}, {"role": "user", "content": msg}],
                            model=model, max_tokens=300, num_ctx=4096, tag="judge")
    if st["prompt_tokens"] >= 4096 - 300:
        print(f"  warning: judge prompt of {st['prompt_tokens']} tokens may be truncated", flush=True)
    cov = out.get("covered") if isinstance(out.get("covered"), list) else []
    # accept true/false as booleans or as strings ("true", "yes", "1"); extra flags are cut off
    cov = [bool(x) if isinstance(x, bool) else str(x).lower() in ("true", "yes", "1") for x in cov][:len(points)]
    valid = len(cov) == len(points)
    return {"covered": cov, "coverage": sum(cov) / len(points) if valid else None, "judge_valid": valid,
            "error": bool(out.get("error", False)), "error_note": str(out.get("error_note", ""))[:300]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2.5:7b")
    ap.add_argument("--files", nargs="*")
    a = ap.parse_args()
    keys = {q["id"]: q for q in load(HERE / "questions.jsonl")}
    if (HERE / "dialogues.jsonl").exists():
        keys.update({d["id"]: d for d in load(HERE / "dialogues.jsonl")})
    files = [Path(f) for f in a.files] if a.files else sorted(p for p in OUT.glob("*.jsonl")
                                                               if not p.name.startswith("judged_"))
    try:
        for f in files:
            dst = OUT / f"judged_{f.name}"
            done = done_ids(dst)
            rows = [r for r in load(f) if r["id"] not in done]
            print(f"{f.name}: {len(done)} judged, {len(rows)} to go", flush=True)
            for r in rows:
                q = keys[r["id"]]
                # a dialogue is graded on its follow-up turn, with the turn-1 question shown for context
                points = q.get("key_points") or q.get("key_points_turn2")
                qtext = q["question"] if "question" in q else (q["turns"][0] + " / follow-up: " + q["turns"][1])
                r.update(grade(a.model, qtext, points, r["answer"]))
                r["judge_model"] = a.model
                with dst.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    finally:
        llm.unload(a.model)
