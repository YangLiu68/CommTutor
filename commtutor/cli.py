"""Command line: chat, ask, quiz, serve, graph.
  python -m commtutor chat --learner yang
  python -m commtutor ask "What is the secrecy rate?"
  python -m commtutor serve --port 8765"""
import argparse
import json
import sys
import textwrap

from . import llm
from .memory import Learner
from .tutor import Config, Tutor


def show(res):
    """Print an answer with its learning path, source labels, time and number of model calls."""
    if res["path"]:
        print("Learning path:", " -> ".join(res["path"]), "| asked:", ", ".join(res["seeds"]))
    print()
    print(res["answer"])
    print()
    for s in res["sources"]:
        print(f"  [{s['tag']}] {s['label']}")
    fixed = f", reviewed and revised ({len(res['issues'])} issues)" if res["issues"] else ""
    print(f"  ({res['wall_s']} s, {res['llm_calls']} model calls{fixed})")


def chat(tutor, learner, cfg):
    """Run the interactive loop: answer questions and handle /quiz, /concepts, /me, /known, /level, /quit."""
    print("CommTutor. Ask about wireless communication, physical-layer security or the thesis project.")
    print("Commands: /quiz <concept>  /concepts  /me  /known <concept>  /level beginner|intermediate  /quit")
    while True:
        try:
            q = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        if q in ("/quit", "/exit"):
            break
        if q == "/concepts":
            for k in sorted(tutor.notes, key=lambda k: tutor.graph.depth[k]):
                print(f"  {k:28s} {tutor.notes[k]['title']}")
            continue
        if q == "/me":
            print(json.dumps({"level": learner.level, "concepts": learner.concepts}, indent=1))
            continue
        if q.startswith("/known "):
            learner.mark_known(q.split(None, 1)[1].strip())
            print("ok")
            continue
        if q.startswith("/level "):
            learner.level = q.split(None, 1)[1].strip()
            learner.save()
            print("ok")
            continue
        if q.startswith("/quiz"):
            parts = q.split(None, 1)
            concept = parts[1].strip() if len(parts) > 1 else (learner.familiar() or ["secrecy-rate"])[0]
            if concept not in tutor.notes:
                print("unknown concept; see /concepts")
                continue
            question, key = tutor.quiz(concept)
            print("quiz>", question)
            reply = input("your answer> ")
            ok, fb = tutor.grade(concept, question, key, reply, learner)
            print(("correct. " if ok else "not quite. ") + fb)
            continue
        show(tutor.ask(q, learner, cfg))


def main(argv=None):
    """Parse the command line and run chat, ask, serve, graph or build; unload the models unless serving."""
    ap = argparse.ArgumentParser(prog="commtutor", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("chat", "ask"):
        p = sub.add_parser(name)
        p.add_argument("--learner", default="default")
        p.add_argument("--level", default=None, choices=["beginner", "intermediate"])
        p.add_argument("--retrieval", default="graph", choices=["none", "plain", "graph"])
        p.add_argument("--no-reflect", action="store_true")
        p.add_argument("--no-memory", action="store_true")
        if name == "ask":
            p.add_argument("question")
            p.add_argument("--json", action="store_true")
    p = sub.add_parser("serve")
    p.add_argument("--port", type=int, default=8765)
    sub.add_parser("graph")
    sub.add_parser("build")
    a = ap.parse_args(argv)

    try:
        if a.cmd == "serve":
            from .web import serve
            serve(a.port)
            return
        tutor = Tutor()
        if a.cmd == "build":
            print(f"{len(tutor.chunks)} chunks indexed ({sum(c.source == 'note' for c in tutor.chunks)} notes)")
            return
        if a.cmd == "graph":
            g = tutor.graph.to_json()
            print(f"{len(g['nodes'])} concepts, {len(g['prereq_edges'])} prerequisite edges, "
                  f"{len(g['related_edges'])} related edges")
            for n in sorted(g["nodes"], key=lambda n: n["depth"]):
                pre = tutor.graph.prereqs[n["id"]]
                print(f"  depth {n['depth']}  {n['id']:28s} <- {', '.join(pre)}")
            return
        learner = Learner(a.learner, persist=not a.no_memory)
        if a.level:
            learner.level = a.level
        cfg = Config(retrieval=a.retrieval, reflect=not a.no_reflect, memory=not a.no_memory)
        if a.cmd == "chat":
            chat(tutor, learner, cfg)
        else:
            res = tutor.ask(a.question, learner, cfg)
            if a.json:
                print(json.dumps(res, ensure_ascii=False, indent=1))
            else:
                show(res)
    finally:
        if a.cmd != "serve":
            llm.unload()


if __name__ == "__main__":
    sys.exit(main())
