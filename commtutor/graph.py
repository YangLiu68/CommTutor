"""Concept graph built from the note front matter: prerequisite edges (a DAG) and related edges."""
import re
from collections import Counter

import numpy as np

LEVELS = {"beginner": 0, "intermediate": 1, "advanced": 2}


class ConceptGraph:
    """Concept graph over the notes: prerequisite edges (must form a DAG), related edges, concept depths,
    and the regex patterns that spot concepts in free text."""
    def __init__(self, notes):
        """Build the graph from `notes` (note id -> parsed note, see kb.parse_note). Edges to unknown ids
        are dropped and a prerequisite cycle raises ValueError. Also compiles one regex per title, id and
        alias of every note, used by `detect`."""
        self.notes = notes
        self.prereqs = {k: [p for p in n["prereqs"] if p in notes] for k, n in notes.items()}
        self.related = {k: [r for r in n["related"] if r in notes] for k, n in notes.items()}
        self.dependents = {k: [] for k in notes}
        for k, ps in self.prereqs.items():
            for p in ps:
                self.dependents[p].append(k)
        self._check_dag()
        self.depth = {k: self._depth(k, {}) for k in notes}
        self._patterns = []
        for k, n in notes.items():
            names = {n["title"], k.replace("-", " ")} | set(n["aliases"])
            for a in sorted(names, key=len, reverse=True):
                a = a.strip()
                if len(a) < 2:
                    continue
                # short all-caps abbreviations (SSR, CSI, PPO) must match case; phrases match any case
                flags = 0 if (a.isupper() and len(a) <= 5) else re.I
                # spaces also match hyphens/newlines; the look-arounds below work as word boundaries
                body = re.escape(a).replace(r"\ ", r"[\s\-]+")
                last = re.split(r"[\s\-]+", a)[-1]
                if len(last) >= 8 and last.isalpha():     # calibration ~ calibrate, eavesdropper ~ eavesdropping
                    body = body[: len(body) - 3] + r"[a-z]*"
                    pat = re.compile(r"(?<![A-Za-z0-9])" + body + r"(?![A-Za-z0-9])", flags)
                else:
                    pat = re.compile(r"(?<![A-Za-z0-9])" + body + r"(?:s|es)?(?![A-Za-z0-9])", flags)
                self._patterns.append((k, pat, len(a)))

    def _check_dag(self):
        """Raise ValueError naming the cycle if the prerequisite edges contain one (depth-first search)."""
        # state: 1 = on the current DFS path (meeting it again closes a cycle), 2 = fully explored
        state = {}

        def visit(k, path):
            """Visit k, then its prerequisites; `path` is the chain of concepts that led to k."""
            if state.get(k) == 1:
                raise ValueError("prerequisite cycle: " + " -> ".join(path + [k]))
            if state.get(k) == 2:
                return
            state[k] = 1
            for p in self.prereqs[k]:
                visit(p, path + [k])
            state[k] = 2
        for k in self.notes:
            visit(k, [])

    def _depth(self, k, memo):
        """Return the depth of k: the length of its longest prerequisite chain (0 if it has none)."""
        if k not in memo:
            memo[k] = 1 + max((self._depth(p, memo) for p in self.prereqs[k]), default=-1)
        return memo[k]

    def title(self, k):
        """Return the display title of concept k, taken from its note."""
        return self.notes[k]["title"]

    def level(self, k):
        """Return the note's difficulty level: 0 beginner, 1 intermediate (also the default), 2 advanced."""
        return LEVELS.get(self.notes[k].get("level", "intermediate"), 1)

    def detect(self, text):
        """Concepts mentioned in a text, most frequent first (longest alias wins on overlaps)."""
        spans, hits = [], Counter()
        for k, pat, _ in sorted(self._patterns, key=lambda x: -x[2]):
            for m in pat.finditer(text):
                if any(m.start() < e and s < m.end() for s, e in spans):
                    continue
                spans.append((m.start(), m.end()))
                hits[k] += 1
        return [k for k, _ in hits.most_common()]

    def learning_path(self, seeds, depth=2, skip=(), limit=4):
        """Prerequisites of the seed concepts up to `depth` hops, ordered basics first (topological),
        leaving out concepts in `skip` (already mastered) and the seeds themselves."""
        found, frontier = {}, list(seeds)
        for d in range(1, depth + 1):
            nxt = []
            for k in frontier:
                for p in self.prereqs.get(k, []):
                    if p not in found and p not in seeds:
                        found[p] = d
                        nxt.append(p)
            frontier = nxt
        path = [p for p in found if p not in skip]
        # nearest prerequisites are the most useful when the list must be cut
        path.sort(key=lambda p: (found[p], -self.depth[p]))
        path = path[:limit]
        return sorted(path, key=lambda p: self.depth[p])

    def adjacency(self, w_prereq=1.0, w_related=0.5):
        """Symmetric concept adjacency: prerequisite edges weigh 1, related edges 0.5."""
        ids = list(self.notes)
        pos = {k: i for i, k in enumerate(ids)}
        a = np.zeros((len(ids), len(ids)))
        for k in ids:
            for p in self.prereqs[k]:
                a[pos[k], pos[p]] = a[pos[p], pos[k]] = max(a[pos[k], pos[p]], w_prereq)
            for r in self.related[k]:
                a[pos[k], pos[r]] = a[pos[r], pos[k]] = max(a[pos[k], pos[r]], w_related)
        return ids, a

    def aggregate(self, feats, alpha=0.5, hops=2):
        """GNN-style neighborhood aggregation without training (APPNP propagation):
        H <- (1 - alpha) * A_hat @ H + alpha * X, repeated `hops` times, where A_hat is the row-normalized
        adjacency with self-loops. Each concept's vector keeps half of its own content and mixes in its
        prerequisites and related concepts, so a question about a concept also matches what it builds on."""
        _, a = self.adjacency()
        a = a + np.eye(len(a))
        a_hat = a / a.sum(axis=1, keepdims=True)
        h = feats
        for _ in range(hops):
            h = (1 - alpha) * a_hat @ h + alpha * feats
        return h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-9)

    def neighbors(self, k):
        """Return every concept linked to k: prerequisites, related concepts and dependents (may repeat)."""
        return self.prereqs.get(k, []) + self.related.get(k, []) + self.dependents.get(k, [])

    def to_json(self):
        """Return the graph as a JSON-ready dict for the graph view: nodes with id, title, level and depth,
        prerequisite edges as [prereq, concept] pairs, and related edges."""
        return {"nodes": [{"id": k, "title": n["title"], "level": n.get("level", ""), "depth": self.depth[k]}
                          for k, n in self.notes.items()],
                "prereq_edges": [[p, k] for k, ps in self.prereqs.items() for p in ps],
                "related_edges": [[k, r] for k, rs in self.related.items() for r in rs]}
