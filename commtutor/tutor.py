"""CommTutor pipeline: (short-term memory) rewrite the question -> (graph) retrieve along the learning path ->
(long-term memory) recall what matters about this learner -> draft a grounded answer -> (answer reflection) check
it against the sources and revise once -> update memory; (learner reflection) every few turns and at the end of a
session, summarize the learner's misconceptions into long-term memory."""
import re
import time
from dataclasses import dataclass

from . import llm
from .graph import ConceptGraph
from .kb import build_chunks, load_notes
from .memory import Learner
from .retrieve import Retriever

TUTOR_RULES = """You are CommTutor, a patient tutor for wireless communication and physical-layer security. \
Your learners are beginners.
Rules:
- Use only facts from the numbered sources. Put the source tag, e.g. [S2], right after each fact you use.
- If the sources do not contain the answer, say so plainly instead of guessing.
- Never invent numbers, formulas or results that are not in the sources.
- Answer in the same language as the learner's question (a Chinese question gets a Chinese answer; keep \
formulas and abbreviations such as SSR or PPO as they are).
- Keep the answer under 250 words.
Format:
1. Start with a direct answer in one or two sentences.
2. If a learning path is given, first explain each of those background concepts in one sentence, in that order.
3. Then explain the idea step by step. If there is a formula, write it and say what each symbol means.
4. If the sources say how this is used in the thesis project (CommFormer-PLS or CALIPER), add one or two \
sentences about that.
5. End with one short question that lets the learner check their understanding, starting with "Check yourself:"."""

PLAIN_RULES = """You are CommTutor, a patient tutor for wireless communication and physical-layer security. \
Your learners are beginners. Answer from your own knowledge. Answer in the same language as the learner's \
question. Keep the answer under 250 words. Start with a direct answer in one or two sentences, explain step by \
step, write any formula with the meaning of each symbol, and end with one short question starting with \
"Check yourself:"."""

CHECK_RULES = """Now act as a strict reviewer of the answer you just wrote. Compare it with the numbered \
sources above and return JSON with these keys:
"unsupported": statements in the answer that the sources do not support (quote them briefly),
"wrong_citations": [S#] tags that point to a source that does not say what the answer claims,
"missing": points from the sources that are needed to answer the question but are left out,
"ok": true if none of the lists has a real problem.
Only list real problems. Use empty lists when the answer is fine."""

GLOSSARY_ZH = """Use these Chinese terms: secrecy rate = 保密速率; sum secrecy rate (SSR) = 和保密速率; \
eavesdropper = 窃听者 (Eve); physical-layer security = 物理层安全; fading = 衰落; path loss = 路径损耗; \
SINR = 信干噪比; SNR = 信噪比; channel capacity = 信道容量; transmit power = 发射功率; outage = 中断; \
interference = 干扰; artificial noise = 人工噪声; jamming = 干扰信号; channel state information = 信道状态信息; \
access point = 接入点; reward = 奖励; reinforcement learning = 强化学习; multi-agent = 多智能体; \
calibration = 校准; policy = 策略."""

LEARNER_REFLECT_RULES = """You review a tutoring log to find what this learner misunderstands. List only \
misunderstandings that the learner's own messages show: a wrong statement, a wrong calculation or a wrong quiz \
answer. Do not list topics the learner merely asked about, and do not list a point the learner got right. \
Return JSON {"misconceptions": [{"concept": "<one id from the concept list>", "text": "<one sentence: what the \
learner believes or did, and the correct idea>"}], "summary": "<one or two sentences: what the learner studied \
and what to practise next>"}. Use an empty list when there is no clear misunderstanding. Write in English."""

MEMORY_NOTE = """What you remember about this learner from earlier sessions (use it only if it is relevant to \
this question; if a misunderstanding listed here matters for this question, correct it explicitly in one \
sentence; never mention unrelated items or claim a misunderstanding that is not listed):"""

PERSONALIZE_RULE = """Personalization: in an earlier session this learner showed the misunderstanding(s) below. If one \
of them matters for this question, begin your answer with one sentence that reminds the learner of it and \
corrects it (for example "Earlier you ...; remember that ..."), then answer as usual. If none matters, ignore them."""

MEMORY_CHECK_NOTE = """Sentences that remind the learner of an earlier misunderstanding come from the tutor's \
memory of this learner, not from the sources; do not list them as unsupported."""

REWRITE_RULES = """Rewrite the learner's latest message as one standalone question in English that can be \
understood without the conversation. Use the conversation only to resolve references such as "it", "this", \
"that formula" or "the second one". Keep technical terms. Output only the question."""


@dataclass
class Config:
    """Switches that select a tutor variant for the ablations; k is the number of retrieved passages."""
    retrieval: str = "graph"     # "none" | "plain" | "graph"
    reflect: bool = True         # answer reflection: check against the sources, revise once
    memory: bool = True          # short-term memory and the learner profile
    longterm: bool = True        # recall episodes and misconceptions from earlier sessions
    aggregate: bool = False      # rank concepts with the graph-aggregated concept vectors
    k: int = 6


def _non_english(s):
    """Return True if the text has more than two CJK characters (code points above U+2E80)."""
    return sum(1 for ch in s if ord(ch) > 0x2E80) > 2


def tidy(answer):
    """Normalize source tags the small model writes loosely ("[ S6]", "[S 2]", "[S1, S3]")."""
    answer = re.sub(r"\[\s*S\s*(\d+)\s*\]", r"[S\1]", answer)
    return re.sub(r"\[\s*S\s*(\d+)\s*[,，]\s*S\s*(\d+)\s*\]", r"[S\1][S\2]", answer)


# a standalone number with optional sign, decimal part and %; not part of a word, a decimal or a tag like [2]
NUM = re.compile(r"(?<![\w.\[])[-−+]?\d+(?:[.,]\d+)?%?(?![\w\]])")


def unsupported_numbers(answer, evidence):
    """Numbers in the answer that appear nowhere in the sources (small integers are ignored)."""
    # normalize the Unicode minus and the LaTeX thousands separator {,} so numbers compare as plain text
    ev = evidence.replace("−", "-").replace("{,}", ",")
    bad = []
    # only the answer body is checked; the closing "Check yourself" question is skipped
    for m in NUM.finditer(answer.split("Check yourself")[0]):
        x = m.group(0).replace("−", "-").lstrip("+")
        core = x.rstrip("%").lstrip("-")
        try:
            if float(core.replace(",", "")) <= 10 and "." not in core:
                continue
        except ValueError:
            continue
        if core not in ev:
            bad.append(x)
    return sorted(set(bad))


class Tutor:
    """The tutor: the concept notes, the prerequisite graph, the retrieval index and the answer pipeline."""
    def __init__(self, notes=None, dense=True, include_thesis=True):
        """Load the notes (unless given), build the concept graph, the chunks (with the thesis sections if
        include_thesis) and the retriever (BM25 only if dense is False)."""
        self.notes = load_notes() if notes is None else notes
        self.graph = ConceptGraph(self.notes)
        self.chunks = build_chunks(self.notes, include_thesis=include_thesis)
        self.retriever = Retriever(self.chunks, self.graph, dense=dense)

    # ------------------------------------------------------------------------------------------ steps
    def standalone(self, question, learner, cfg):
        """Rewrite the learner's message into a standalone English query, using the last two turns.
        Without history an English question is returned unchanged (no model call)."""
        hist = learner.recent(2) if (cfg.memory and learner) else []
        if not hist and not _non_english(question):
            return question
        conv = "\n".join(f"Learner: {h['q']}\nTutor (summary): {h['a'][:300]}" for h in hist)
        msg = (f"Conversation so far:\n{conv}\n\n" if conv else "") + f"Latest message: {question}"
        out, _ = llm.chat([{"role": "system", "content": REWRITE_RULES}, {"role": "user", "content": msg}],
                          max_tokens=80, tag="rewrite")
        return out.strip().strip('"').splitlines()[0] if out.strip() else question

    def retrieve(self, query, learner, cfg):
        """Retrieve passages in the mode cfg.retrieval; return (chunks, {"seeds": ..., "path": ...}), where
        seeds are the asked concepts and path the prerequisites to explain first. Graph mode skips mastered
        prerequisites and looks two hops back for beginners, one otherwise."""
        if cfg.retrieval == "none":
            return [], {"seeds": [], "path": []}
        if cfg.retrieval == "plain":
            return self.retriever.search(query, k=cfg.k)
        mastered = learner.mastered() if (cfg.memory and learner) else set()
        depth = 2 if (not learner or learner.level == "beginner") else 1
        return self.retriever.search_graph(query, k=cfg.k, mastered=mastered, depth=depth, aggregate=cfg.aggregate)

    def recall(self, query, learner, cfg):
        """Long-term memories worth bringing into this answer (episodes from before the current session)."""
        if not (cfg.memory and cfg.longterm and learner and learner.episodes) or self.retriever.emb is None:
            return []
        start = learner.history[0].get("t", 0.0) if learner.history else None
        return learner.recall(self.retriever.query_emb(query), k=3, before=start)

    def memory_block(self, memories):
        """Format recalled memories for the prompt, one line each: when, kind, concepts and text."""
        lines = []
        for m in memories:
            when = "earlier today" if m["days_ago"] < 1 else f"{m['days_ago']:.0f} days ago"
            names = ", ".join(self.graph.title(c) for c in m["concepts"] if c in self.notes)
            kind = {"misconception": "misunderstanding", "summary": "learning summary", "quiz": "quiz",
                    "turn": "question"}.get(m["kind"], m["kind"])
            lines.append(f"- {when}, {kind}" + (f" ({names})" if names else "") + f": {m['text']}")
        return MEMORY_NOTE + "\n" + "\n".join(lines)

    @staticmethod
    def evidence_block(chunks):
        """Number the retrieved chunks [S1], [S2], ... with their citation labels, as the prompt's sources."""
        return "\n\n".join(f"[S{i}] ({c.cite_label()})\n{c.text}" for i, c in enumerate(chunks, 1))

    def draft(self, question, query, chunks, info, learner, cfg, memories=()):
        """Returns the draft and the messages that produced it; the review and the revision continue the
        same conversation, so the local server reuses the cached prompt instead of reading it again."""
        if cfg.retrieval == "none":
            msgs = [{"role": "system", "content": PLAIN_RULES}, {"role": "user", "content": question}]
            return tidy(llm.chat(msgs, tag="draft")[0]), msgs
        parts = [f"Learner level: {learner.level if learner else 'beginner'}."]
        if cfg.memory and learner and learner.familiar():
            parts.append("The learner has already studied: "
                         + ", ".join(self.graph.title(k) for k in learner.familiar()[:8] if k in self.notes) + ".")
        if memories:
            parts.append(self.memory_block(memories))
        if info["path"]:
            parts.append("Learning path (explain these first, briefly): "
                         + " -> ".join(self.graph.title(p) for p in info["path"]))
        parts.append("Sources:\n" + self.evidence_block(chunks))
        if _non_english(question):
            parts.append(GLOSSARY_ZH)
        parts.append(f"Question: {question}" + (f"\n(Meaning: {query})" if query != question else ""))
        mis = [m for m in memories if m["kind"] == "misconception"]
        if mis:                         # placed after the question, where the small model attends to it
            parts.append(PERSONALIZE_RULE + "\n" + "\n".join(f"- {m['text']}" for m in mis))
        msgs = [{"role": "system", "content": TUTOR_RULES}, {"role": "user", "content": "\n\n".join(parts)}]
        return tidy(llm.chat(msgs, tag="draft")[0]), msgs

    def verify(self, msgs, answer, chunks, memories=()):
        """Answer reflection: check the draft with rule-based tests (no [S#] tag, tags out of range, numbers
        not in the sources) and with a model review that continues the drafting conversation.
        Returns (issues as instructions for the revision, details of both checks)."""
        ev = self.evidence_block(chunks) + "".join("\n" + m["text"] for m in memories)
        issues = []
        tags = {int(t) for t in re.findall(r"\[S(\d+)\]", answer)}
        if not tags:
            issues.append("The answer cites no source; add [S#] tags after the facts taken from the sources.")
        bad_tags = sorted(t for t in tags if t < 1 or t > len(chunks))
        if bad_tags:
            issues.append(f"Tags {bad_tags} do not exist; there are only {len(chunks)} sources.")
        nums = unsupported_numbers(answer, ev)
        if nums:
            issues.append(f"These numbers do not appear in the sources: {nums}. Remove them or use the source values.")
        rules = CHECK_RULES + ("\n" + MEMORY_CHECK_NOTE if memories else "")
        crit, _ = llm.chat_json(msgs + [{"role": "assistant", "content": answer},
                                        {"role": "user", "content": rules}], max_tokens=400, tag="check")
        for key in ("unsupported", "wrong_citations", "missing"):
            items = crit.get(key) or []
            if isinstance(items, list):
                items = [str(x) for x in items if str(x).strip()][:4]
                if items:
                    issues.append(f"{key.replace('_', ' ')}: " + "; ".join(items))
        return issues, {"deterministic": {"no_citations": not tags, "bad_tags": bad_tags, "numbers": nums},
                        "critique": crit}

    def revise(self, msgs, answer, issues):
        """Ask the model, in the same conversation, to rewrite its answer fixing the listed issues."""
        fix = ("A reviewer found these problems in your answer:\n- " + "\n- ".join(issues) +
               "\n\nWrite the corrected answer. Keep everything that is correct and supported by the sources, fix "
               "or remove the rest, and follow the format rules. Output only the answer.")
        return tidy(llm.chat(msgs + [{"role": "assistant", "content": answer}, {"role": "user", "content": fix}],
                             tag="revise")[0])

    # ------------------------------------------------------------------------------------------ public
    def ask(self, question, learner=None, cfg=None):
        """Answer one learner message: rewrite -> retrieve -> recall -> draft -> verify and revise once ->
        record the turn (and reflect on the learner after 4 unreflected turns or quiz answers).
        Returns a dict with the answer, draft, review, sources, recalled memories and time/token stats."""
        cfg = cfg or Config()
        t0 = time.time()
        # the model calls made for this answer are llm.STATS[n0:]
        n0 = len(llm.STATS)
        query = self.standalone(question, learner, cfg) if cfg.retrieval != "none" else question
        chunks, info = self.retrieve(query, learner, cfg)
        memories = self.recall(query, learner, cfg) if cfg.retrieval != "none" else []
        answer, msgs = self.draft(question, query, chunks, info, learner, cfg, memories)
        draft, issues, review = answer, [], None
        if cfg.reflect and chunks:
            issues, review = self.verify(msgs, answer, chunks, memories)
            if issues:
                answer = self.revise(msgs, answer, issues)
        # concepts of this turn: the asked concepts and the learning path, deduplicated in order
        concepts = list(dict.fromkeys(info["seeds"] + info["path"]))
        if not concepts:
            concepts = self.graph.detect(query)[:3]
        reflection = None
        if learner is not None and cfg.memory:
            emb = self.retriever.query_emb(query) if self.retriever.emb is not None else None
            learner.record_turn(question, query, answer, concepts, emb)
            if cfg.longterm and learner.unreflected >= 4:
                reflection = self.reflect_learner(learner)
        calls = llm.STATS[n0:]
        return {"question": question, "standalone": query, "answer": answer, "draft": draft,
                "issues": issues, "review": review, "seeds": info["seeds"], "path": info["path"],
                "sources": [{"tag": f"S{i}", "id": c.id, "label": c.cite_label(), "text": c.text}
                            for i, c in enumerate(chunks, 1)],
                "concepts": concepts, "memories": memories, "reflection": reflection,
                "wall_s": round(time.time() - t0, 2),
                "llm_calls": len(calls), "calls": [{k: c[k] for k in ("tag", "prompt_tokens", "output_tokens",
                                                                    "prompt_s", "output_s", "load_s", "wall_s")}
                                                   for c in calls],
                "output_tokens": sum(c["output_tokens"] for c in calls),
                "prompt_tokens": sum(c["prompt_tokens"] for c in calls)}

    # ------------------------------------------------------------------------------------------ learner reflection
    def reflect_learner(self, learner):
        """Summarize the turns and quiz answers since the last reflection into misconceptions and a short
        learning summary, and store them in long-term memory."""
        # every reflection stores a "summary" episode, so the newest one marks the previous reflection
        since = max((e["t"] for e in learner.episodes if e["kind"] == "summary"), default=0.0)
        turns = [h for h in learner.history if h.get("t", 0) > since]
        quizzes = [q for q in learner.quizzes if q["t"] > since]
        learner.unreflected = 0
        if not turns and not quizzes:
            learner.save()
            return None
        log = [f"Learner: {h['q']}\nTutor (start of answer): {h['a'][:300]}" for h in turns]
        log += [f"Quiz on {q['concept']}: {q['q']}\nLearner's answer: {q.get('reply', '')}\n"
                f"Graded: {'correct' if q['correct'] else 'wrong'}" for q in quizzes]
        concepts = "\n".join(f"{k}: {n['title']}" for k, n in self.notes.items())
        out, _ = llm.chat_json([{"role": "system", "content": LEARNER_REFLECT_RULES},
                                {"role": "user", "content": f"Concept list:\n{concepts}\n\nLog:\n" + "\n\n".join(log)}],
                               max_tokens=400, tag="learner_reflect")
        found = []
        for m in out.get("misconceptions") or []:
            if not isinstance(m, dict) or not str(m.get("text", "")).strip():
                continue
            c = str(m.get("concept", "")).strip()
            cs = [c] if c in self.notes else []
            found.append({"concept": c if cs else "", "text": str(m["text"]).strip()})
        summary = str(out.get("summary", "")).strip()
        # embed the misconceptions and then the summary in one batch; the summary's vector is embs[len(found)]
        texts = [f["text"] for f in found] + ([summary] if summary else [])
        embs = llm.embed(texts, kind="document") if (texts and self.retriever.emb is not None) else [None] * len(texts)
        for f, e in zip(found, embs):
            learner.remember("misconception", f["text"], [f["concept"]] if f["concept"] else [], e)
        if summary:
            learner.remember("summary", summary, [], embs[len(found)])
            learner.summary = summary
        else:
            learner.remember("summary", "(no summary)", [], None)     # marks the time of this reflection
        learner.save()
        return {"misconceptions": found, "summary": summary}

    def end_session(self, learner, cfg=None):
        """Reflect on what is left of the session, then clear the short-term memory."""
        cfg = cfg or Config()
        out = self.reflect_learner(learner) if (cfg.longterm and learner.unreflected) else None
        learner.new_session()
        return out

    # ------------------------------------------------------------------------------------------ quiz
    def quiz(self, concept):
        """Write one short quiz question from the concept's note; return (question, answer key)."""
        n = self.notes[concept]
        out, _ = llm.chat_json([
            {"role": "system", "content": "You write one short quiz question for a beginner, answerable from the "
                                          "note. Return JSON {\"question\": str, \"answer_key\": str}."},
            {"role": "user", "content": f"Note: {n['title']}\n{n['body']}"}], max_tokens=200, tag="quiz")
        return out.get("question", f"In your own words, what is {n['title'].lower()}?"), out.get("answer_key", "")

    def grade(self, concept, question, key, reply, learner=None):
        """Grade the learner's quiz reply against the note and the answer key; return (correct, feedback).
        With a learner the result is recorded, and a wrong answer triggers a learner reflection."""
        n = self.notes[concept]
        out, _ = llm.chat_json([
            {"role": "system", "content": "You grade a beginner's answer to a quiz question using the note and the "
                                          "answer key. Accept answers in any language and in the learner's own "
                                          "words. Return JSON {\"correct\": true|false, \"feedback\": str} with "
                                          "feedback in the learner's language, two sentences at most."},
            {"role": "user", "content": f"Note:\n{n['body']}\n\nQuestion: {question}\nAnswer key: {key}\n"
                                        f"Learner's answer: {reply}"}], max_tokens=200, tag="grade")
        correct = bool(out.get("correct", False))
        if learner is not None:
            emb = llm.embed([f"{question} {reply}"], kind="query")[0] if self.retriever.emb is not None else None
            learner.record_quiz(concept, question, correct, reply, emb)
            if not correct:
                self.reflect_learner(learner)            # a wrong quiz answer is the clearest sign of a misconception
        return correct, out.get("feedback", "")
