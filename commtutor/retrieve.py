"""Retrieval: BM25 + dense embeddings fused by reciprocal rank, and the graph-enhanced variant that adds
the definitions of the asked concepts and of their missing prerequisites, ordered basics first."""
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

from . import llm
from .kb import ROOT, Chunk, fingerprint

STOP = set("""a an the of to in on for and or is are was were be been by with as at from that this these those it its
into than then there their them they we our you your i me my what which who whom how why when where does do did can
could should would will shall may might must not no yes if so such about between over under also only more most
very much many each per via vs versus""".split())


def tokens(text):
    """Return the BM25 tokens of a text: lower-case runs of [a-z0-9_] without stop words and 1-character
    words, with a crude plural stem (a final 's' is dropped from words over 4 letters not ending in 'ss')."""
    out = []
    for w in re.findall(r"[a-z0-9_]+", text.lower()):
        if w in STOP or len(w) < 2:
            continue
        if len(w) > 4 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.append(w)
    return out


class BM25:
    """Okapi BM25 keyword scorer over a fixed list of documents (k1: term-frequency saturation,
    b: document-length normalization)."""
    def __init__(self, docs, k1=1.5, b=0.75):
        """Tokenize the documents (list of str) and precompute term counts, lengths and idf."""
        self.docs = [Counter(tokens(d)) for d in docs]
        self.len = np.array([sum(d.values()) for d in self.docs], dtype=float)
        self.avg = self.len.mean()
        df = Counter(w for d in self.docs for w in d)
        n = len(docs)
        # idf = log(1 + (N - df + 0.5) / (df + 0.5)); the "1 +" keeps it positive for very common terms
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        self.k1, self.b = k1, b

    def scores(self, query):
        """Return the BM25 score of every document for the query, an array of shape (n_docs,):
        sum over query tokens of idf * f * (k1 + 1) / (f + k1 * (1 - b + b * doc_len / avg_len)),
        where f is the token's count in the document."""
        q = tokens(query)
        s = np.zeros(len(self.docs))
        for i, d in enumerate(self.docs):
            norm = self.k1 * (1 - self.b + self.b * self.len[i] / self.avg)
            for w in q:
                f = d.get(w, 0)
                if f:
                    s[i] += self.idf[w] * f * (self.k1 + 1) / (f + norm)
        return s


class Retriever:
    """Hybrid retriever over the knowledge-base chunks: BM25 + dense embeddings (`search`) and the variant
    enhanced with the concept graph and the learner's mastery (`search_graph`)."""
    def __init__(self, chunks, graph, dense=True, cache_dir=ROOT / "data"):
        """Tag every chunk with the concepts it mentions, build the BM25 index and, if `dense`, load or
        compute the chunk embeddings (cached as data/emb_<fingerprint>_<model>.npy). The graph-aggregated
        concept vectors are built only when every concept has a note chunk."""
        self.chunks, self.graph = chunks, graph
        self.by_id = {c.id: c for c in chunks}
        for c in chunks:                                  # concept tags for every chunk
            c.concepts = ([c.doc] if c.source == "note" else []) + \
                [k for k in graph.detect(c.title + "\n" + c.text) if k != c.doc]
        self.bm25 = BM25([c.title + "\n" + c.text for c in chunks])
        self.emb = None
        if dense:
            cache_dir.mkdir(parents=True, exist_ok=True)
            f = cache_dir / f"emb_{fingerprint(chunks)}_{llm.EMB_MODEL.replace(':', '_')}.npy"
            if f.exists():
                self.emb = np.load(f)
            else:
                self.emb = llm.embed([c.title + "\n" + c.text for c in chunks], kind="document")
                np.save(f, self.emb)
        # concept vectors: the embedding of each concept's note, then aggregated over the concept graph
        self.concept_ids, self.concept_agg = [], None
        if self.emb is not None:
            ids = [k for k in graph.notes if f"note:{k}" in self.by_id]
            pos = {c.id: i for i, c in enumerate(chunks)}
            feats = np.stack([self.emb[pos[f"note:{k}"]] for k in ids])
            if ids == list(graph.notes):
                self.concept_ids, self.concept_agg = ids, graph.aggregate(feats)
        self._qcache = {}

    def query_emb(self, query):
        """Return the L2-normalized embedding of a query (1-D array), cached per query string."""
        if query not in self._qcache:
            self._qcache[query] = llm.embed([query], kind="query")[0]
        return self._qcache[query]

    def concept_scores(self, query):
        """Relevance of every concept to the query, from the aggregated concept vectors, scaled to [0, 1]."""
        s = self.concept_agg @ self.query_emb(query)
        s = (s - s.min()) / max(s.max() - s.min(), 1e-9)
        return dict(zip(self.concept_ids, s.tolist()))

    # ------------------------------------------------------------------------------------- plain hybrid
    def ranked(self, query):
        """All chunk indices with fused RRF scores (BM25 + dense), best first."""
        fused = np.zeros(len(self.chunks))
        lists = [self.bm25.scores(query)]
        if self.emb is not None:
            lists.append(self.emb @ self.query_emb(query))
        for s in lists:
            order = np.argsort(-s)
            # RRF: each list adds 1 / (60 + rank), rank 1 = best; 60 is the customary RRF constant
            fused[order] += 1.0 / (60 + np.arange(1, len(order) + 1))
        order = np.argsort(-fused)
        return [(int(i), float(fused[i])) for i in order]

    def search(self, query, k=6):
        """Plain hybrid retrieval: the k best chunks by fused rank, at most 2 per note or thesis section.
        Returns (chunks, info) with empty "seeds" and "path", the same shape as `search_graph`."""
        hits, per_sec = [], Counter()
        for i, s in self.ranked(query):
            c = self.chunks[i]
            sec = c.title
            if per_sec[sec] >= 2:
                continue
            per_sec[sec] += 1
            hits.append(c)
            if len(hits) == k:
                break
        return hits, {"seeds": [], "path": []}

    # ------------------------------------------------------------------------------------- graph-enhanced
    def brief(self, concept):
        """A one-sentence definition of a concept (the "In one sentence" section of its note)."""
        body = self.graph.notes[concept]["body"]
        m = re.search(r"## In one sentence\s*\n(.*?)(\n## |\Z)", body, re.S)
        text = (m.group(1) if m else body.split("\n\n")[0]).strip()
        return Chunk(id=f"brief:{concept}", source="brief", doc=concept, title=self.graph.title(concept), text=text)

    def search_graph(self, query, k=6, mastered=(), depth=2, max_path=3, aggregate=False):
        """Same number of main passages as `search`, but (1) the notes of the asked concepts are always
        included, (2) passages about the asked concepts and their prerequisites get a bonus, and (3) one-sentence
        definitions of the prerequisites the learner has not mastered are added as background, ordered along the
        prerequisite graph so the answer can build up from the basics.
        With aggregate=True the concepts are ranked by the graph-aggregated concept vectors instead of by the
        rank of their notes, and passages get a further bonus for the relevance of the concepts they mention.
        With aggregate="rank" the asked concepts are found as without aggregation, and the aggregated relevance
        only orders the prerequisites and gives the passage bonus."""
        ranked = self.ranked(query)
        g = self.graph
        note_rank = {self.chunks[i].doc: r for r, (i, _) in enumerate(ranked) if self.chunks[i].source == "note"}
        named = g.detect(query)[:3]
        if aggregate == "rank" and self.concept_agg is not None:
            rel = self.concept_scores(query)
            order = lambda c: -rel.get(c, 0.0)
            seeds = list(named)
            top_note = next((self.chunks[i].doc for i, _ in ranked[:3] if self.chunks[i].source == "note"), None)
            if top_note and top_note not in seeds and len(seeds) < 3:
                seeds.append(top_note)
            if not seeds:
                seeds = sorted(rel, key=rel.get, reverse=True)[:2]
            seeds = sorted(seeds, key=lambda s: note_rank.get(s, 999))[:2]
        elif aggregate and self.concept_agg is not None:
            rel = self.concept_scores(query)
            # concepts named in the question count first; the aggregated relevance fills in and orders them
            cand = set(named) | set(sorted(rel, key=rel.get, reverse=True)[:3])
            seeds = sorted(cand, key=lambda c: rel[c] + (0.2 if c in named else 0.0), reverse=True)[:2]
            order = lambda c: -rel.get(c, 0.0)
        else:
            rel = None
            seeds = list(named)
            top_note = next((self.chunks[i].doc for i, _ in ranked[:3] if self.chunks[i].source == "note"), None)
            if top_note and top_note not in seeds and len(seeds) < 3:
                seeds.append(top_note)                        # paraphrased questions name no alias
            if not seeds:
                votes = Counter()
                for i, s in ranked[:5]:
                    for j, cpt in enumerate(self.chunks[i].concepts[:3]):
                        votes[cpt] += s / (1 + j)
                seeds = [c for c, _ in votes.most_common(2)]
            seeds = sorted(seeds, key=lambda s: note_rank.get(s, 999))[:2]
            order = lambda c: note_rank.get(c, 999)
        cand = g.learning_path(seeds, depth=depth, skip=set(mastered), limit=99)
        path = sorted(cand, key=order)[:max_path]                              # most relevant prerequisites
        path.sort(key=lambda p: g.depth[p])                                    # then basics first

        chosen, per_sec = [], Counter()

        def take(c):
            """Add chunk c unless it is already chosen, k chunks are chosen, or its section already has 2."""
            if c in chosen or len(chosen) >= k or per_sec[c.title] >= 2:
                return
            per_sec[c.title] += 1
            chosen.append(c)

        for s in seeds:
            if f"note:{s}" in self.by_id:
                take(self.by_id[f"note:{s}"])
        want = set(seeds) | set(path)
        scored = []
        for i, base in ranked[:40]:
            c = self.chunks[i]
            if c.source == "note" and c.doc in path:
                continue                                  # prerequisites come in as short background instead
            # bonuses on the RRF scale (best fused score 2/61 = 0.033): +0.004 per seed/path concept among
            # the chunk's first 6 concept tags, and up to +0.006 more from the aggregated concept relevance
            bonus = 0.004 * len(want & set(c.concepts[:6]))
            if rel is not None and c.concepts:
                bonus += 0.006 * max(rel.get(x, 0.0) for x in c.concepts[:6])
            scored.append((base + bonus, i))
        for _, i in sorted(scored, reverse=True):
            take(self.chunks[i])
        background = [self.brief(p) for p in path]
        return background + chosen, {"seeds": seeds, "path": path}
