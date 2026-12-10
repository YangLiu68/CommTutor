"""Learner memory in two levels.
Short-term: the turns of the current session, used to understand follow-up questions.
Long-term: per-concept exposure and quiz mastery, plus episodes (past questions, quiz results, misconceptions
and reflection summaries) that are recalled by similarity to the current question and fade with time."""
import json
import math
import time
from pathlib import Path

import numpy as np

from .kb import ROOT

LEARNER_DIR = ROOT / "data" / "learners"
DAY = 86400.0
# how much an episode of each kind counts when it is recalled; misconceptions matter most
IMPORTANCE = {"misconception": 1.0, "summary": 0.8, "quiz": 0.7, "turn": 0.5}


class Learner:
    """Memory of one learner, stored as JSON in data/learners/<name>.json (or at `path`).
    With persist=False nothing is read from or written to disk (evaluation runs, --no-memory)."""
    def __init__(self, name="default", path=None, level="beginner", persist=True):
        """Create an empty memory, then load the saved one if `persist` is on and the file exists."""
        self.name = name
        self.path = Path(path) if path else LEARNER_DIR / f"{name}.json"
        self.persist = persist
        self.level = level
        self.concepts = {}          # id -> {"seen": n, "mastery": 0..1, "last": time}
        self.history = []           # short-term: turns of the current session {"q", "standalone", "a", "concepts"}
        self.quizzes = []
        self.episodes = []          # long-term: {"t", "kind", "text", "concepts", "emb"}
        self.summary = ""           # latest reflection summary
        self.unreflected = 0        # turns and quizzes since the last reflection
        if persist and self.path.exists():
            d = json.loads(self.path.read_text(encoding="utf-8"))
            self.level = d.get("level", level)
            self.concepts = d.get("concepts", {})
            self.history = d.get("history", [])
            self.quizzes = d.get("quizzes", [])
            self.episodes = d.get("episodes", [])
            self.summary = d.get("summary", "")
            self.unreflected = d.get("unreflected", 0)

    def save(self):
        """Write the memory to its JSON file (no-op if not persistent), keeping only the last 12 turns,
        50 quizzes and 300 episodes."""
        if not self.persist:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"name": self.name, "level": self.level, "concepts": self.concepts,
                                         "history": self.history[-12:], "quizzes": self.quizzes[-50:],
                                         "episodes": self.episodes[-300:], "summary": self.summary,
                                         "unreflected": self.unreflected},
                                        ensure_ascii=False, indent=1), encoding="utf-8")

    def _c(self, k):
        """Return the record {"seen", "mastery", "last"} of concept k, creating an empty one if missing."""
        return self.concepts.setdefault(k, {"seen": 0, "mastery": 0.0, "last": 0})

    def mastered(self, threshold=0.7):
        """Return the set of concept ids whose mastery (0..1) is at least `threshold`."""
        return {k for k, v in self.concepts.items() if v["mastery"] >= threshold}

    def familiar(self):
        """Return the concepts that came up in at least one turn, most often seen first."""
        return [k for k, v in sorted(self.concepts.items(), key=lambda kv: -kv[1]["seen"]) if v["seen"] > 0]

    # ------------------------------------------------------------------------------------- short-term
    def record_turn(self, question, standalone, answer, concepts, emb=None):
        """Record one question/answer turn: count its concepts as seen, add it to the short-term history
        (answer cut to 600 chars, last 12 turns kept), store it as a "turn" episode with `emb` (the embedding
        of the standalone question), count it toward the next reflection and save."""
        for k in concepts:
            c = self._c(k)
            c["seen"] += 1
            c["last"] = time.time()
        self.history.append({"q": question, "standalone": standalone, "a": answer[:600], "concepts": concepts,
                             "t": time.time()})
        self.history = self.history[-12:]
        self.remember("turn", f"Asked: {question}", concepts, emb)
        self.unreflected += 1
        self.save()

    def recent(self, n=2):
        """Return the last n turns of the current session (used to rewrite follow-up questions)."""
        return self.history[-n:]

    def new_session(self):
        """End the current conversation: follow-ups no longer refer to it, the long-term memory stays."""
        self.history = []
        self.save()

    # ------------------------------------------------------------------------------------- long-term
    def remember(self, kind, text, concepts=(), emb=None, t=None):
        """Append a long-term episode ("turn", "quiz", "misconception" or "summary"); `t` defaults to now.
        The embedding is rounded to 4 decimals to keep the JSON small. Does not save by itself."""
        e = None if emb is None else [round(float(x), 4) for x in emb]
        self.episodes.append({"t": time.time() if t is None else t, "kind": kind, "text": text,
                              "concepts": list(concepts), "emb": e})

    def recall(self, query_emb, k=3, half_life_days=7.0, min_relevance=0.55, kinds=None, now=None, before=None):
        """Episodes most worth recalling for a question: importance x relevance x recency, where relevance is
        the cosine similarity to the question and recency halves every `half_life_days`. Only episodes older
        than `before` (the start of the current session) are considered when it is given."""
        now = time.time() if now is None else now
        q = np.asarray(query_emb, dtype=float)
        scored = []
        for e in self.episodes:
            if e.get("emb") is None or (kinds and e["kind"] not in kinds) or (before is not None and e["t"] >= before):
                continue
            # the embeddings are L2-normalized, so the dot product is the cosine similarity
            rel = float(np.dot(q, np.asarray(e["emb"])))
            if rel < min_relevance:
                continue
            # exponential decay with age: 1 now, 0.5 after one half-life, 0.25 after two
            recency = math.pow(0.5, max(now - e["t"], 0.0) / (half_life_days * DAY))
            scored.append((IMPORTANCE.get(e["kind"], 0.5) * rel * recency, rel, recency, e))
        scored.sort(key=lambda x: -x[0])
        return [{"score": round(s, 3), "relevance": round(r, 3), "recency": round(c, 3), "kind": e["kind"],
                 "text": e["text"], "concepts": e["concepts"], "days_ago": round((now - e["t"]) / DAY, 1)}
                for s, r, c, e in scored[:k]]

    def misconceptions(self):
        """Return all stored misconception episodes, oldest first."""
        return [e for e in self.episodes if e["kind"] == "misconception"]

    def record_quiz(self, concept, question, correct, reply="", emb=None):
        """Record a quiz answer: update the concept's mastery, log the quiz, store it as a "quiz" episode
        (with embedding `emb`), count it toward the next reflection and save."""
        c = self._c(concept)
        # exponential moving average of quiz results: from 0, three correct answers in a row give
        # 0.4, 0.64, 0.78, which passes the default 0.7 mastery threshold
        c["mastery"] = round(0.6 * c["mastery"] + 0.4 * (1.0 if correct else 0.0), 3)
        c["last"] = time.time()
        self.quizzes.append({"concept": concept, "q": question, "reply": reply, "correct": bool(correct),
                             "t": time.time()})
        self.remember("quiz", f"Quiz on {concept}: {'correct' if correct else 'wrong'}. Q: {question} "
                              f"Learner: {reply}", [concept], emb)
        self.unreflected += 1
        self.save()

    def mark_known(self, concept):
        """Set the concept's mastery to 1.0 (the learner says they already know it) and save."""
        self._c(concept)["mastery"] = 1.0
        self.save()

    def shift_time(self, seconds):
        """Move the whole memory into the past (used to simulate a later session in the evaluation)."""
        for e in self.episodes:
            e["t"] -= seconds
        for h in self.history:
            h["t"] = h.get("t", time.time()) - seconds
