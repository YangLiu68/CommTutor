"""Write the report appendix files from the tutor itself, so they cannot drift from the code:
  appendix/concepts.tex   one row per concept note (group, level, depth, prerequisites)
  appendix/prompt_*.txt   the instructions given to the model
  python docs/make_report_appendix.py ../thesis/appendix"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from commtutor import tutor as T                # noqa: E402
from commtutor.graph import ConceptGraph        # noqa: E402
from commtutor.kb import load_notes             # noqa: E402

# reuse the concept groups of the figure: evaluate the GROUPS dict literal from the source of draw_graph.py
src = (ROOT / "docs" / "draw_graph.py").read_text()
GROUPS = eval(src[src.index("GROUPS = {") + len("GROUPS = "):src.index("}", src.index("GROUPS = {")) + 1])


def tex(s):
    """Escape the LaTeX special characters (backslash, &, %, _ and #) in a text for the table."""
    return (s.replace("\\", "\\textbackslash{}").replace("&", "\\&").replace("%", "\\%").replace("_", "\\_")
             .replace("#", "\\#"))


def main(out):
    """Write concepts.tex (a longtable of the concept notes, by group) and one prompt_<name>.txt per model
    instruction (tutor, review, rewrite, memory, reflection and judge prompts) into the directory `out`."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    notes = load_notes()
    g = ConceptGraph(notes)
    rows = []
    for gname, ids in GROUPS.items():
        rows.append(f"\\multicolumn{{4}}{{@{{}}l}}{{\\textit{{{tex(gname)}}}}} \\\\")
        for k in sorted(ids, key=lambda k: (g.depth[k], notes[k]["title"])):
            n = notes[k]
            pre = ", ".join(notes[p]["title"] for p in g.prereqs[k]) or "--"
            rows.append(f"{tex(n['title'])} & {n.get('level', '')[:1].upper()} & {g.depth[k]} & {tex(pre)} \\\\")
    head = ("\\begin{longtable}{@{}>{\\raggedright\\arraybackslash}p{0.33\\textwidth} c c "
            ">{\\raggedright\\arraybackslash}p{0.47\\textwidth}@{}}\n"
            "\\caption[The concept notes]{The concept notes by group: level, depth in the prerequisite graph and "
            "direct prerequisites.}\\label{tab:concepts}\\\\\n"
            "\\toprule\nConcept & Level & Depth & Prerequisites \\\\\n\\midrule\n\\endfirsthead\n"
            "\\toprule\nConcept & Level & Depth & Prerequisites \\\\\n\\midrule\n\\endhead\n"
            "\\bottomrule\n\\endfoot\n")
    (out / "concepts.tex").write_text(head + "\n".join(rows) + "\n\\end{longtable}\n", encoding="utf-8")
    prompts = {"tutor": T.TUTOR_RULES, "plain": T.PLAIN_RULES, "check": T.CHECK_RULES, "rewrite": T.REWRITE_RULES,
               "memory": T.MEMORY_NOTE, "personalize": T.PERSONALIZE_RULE, "check_memory": T.MEMORY_CHECK_NOTE,
               "learner_reflect": T.LEARNER_REFLECT_RULES}
    # the judge prompts live in eval/ (on sys.path, see above)
    import judge
    import judge_personal
    prompts["judge"] = judge.RULES
    prompts["judge_address"] = judge_personal.ADDRESS_RULES
    for k, v in prompts.items():
        (out / f"prompt_{k}.txt").write_text(v.strip() + "\n", encoding="utf-8")
    print(f"{len(notes)} concepts, {len(prompts)} prompts -> {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT.parent / "thesis" / "appendix")
