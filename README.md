# CommTutor: a graph-enhanced RAG tutor for wireless communication

CommTutor answers a learner's questions about wireless communication, physical-layer security (PLS),
multi-agent reinforcement learning and the student's research project in this area.
Every answer is built from course notes and a research report, cites its sources, starts from the background
the learner is missing, and ends with a short check question. The tutor remembers each learner across sessions,
including the misconceptions they showed, and brings them up when they matter again. It runs entirely on a laptop
with a 4-billion-parameter model, so no data leaves the machine.

**This public repository contains the code, the evaluation scripts and this README.** The learning material
(33 concept notes in `notes/` and a frozen copy of the research report in `corpus/research_report/`), the
evaluation sets and the recorded answers and grades are not included, because the research they describe is not
yet published. The notes are Markdown files with a short front matter (id, title, aliases, level, prerequisites,
related notes); `commtutor/kb.py` shows the format it reads.

It implements the components promised in the culminating-experience proposal
("A Graph-Enhanced RAG Tutor for Wireless Communication Education"):

| Proposal item | Implementation |
|---|---|
| Wireless communication knowledge base | 33 concept notes written for beginners (`notes/`), plus the research report (8 chapters) cut into 90 passages |
| Concept graph of how topics relate | Each note lists its prerequisites and related notes; together they form a graph of 33 concepts and 44 prerequisite edges (figure below) |
| Graph-enhanced retrieval | Hybrid keyword (BM25) and embedding search, plus the notes of the asked concepts and short definitions of their missing prerequisites, ordered basics first |
| GNN-inspired aggregation | Training-free APPNP propagation of concept embeddings over the graph (option `aggregate`; evaluated, no gain, off by default) |
| Hierarchical memory | Short-term: the session's turns, used to rewrite follow-up questions. Long-term: a profile (concepts seen, quiz mastery) and episodes (questions, quiz answers, misconceptions, summaries) recalled by importance x similarity x recency (half-life 7 days) |
| Reflection | On each answer: source tags valid, every number present in the sources, and a self-review; problems lead to one revision. On the learner: every 4 turns, at the end of a session and after a wrong quiz answer, the model records the misconceptions the learner showed |
| Evaluation | 52 questions, 12 follow-up dialogues and 16 two-session personalization scenarios written separately from the system (below) |

## How an answer is made

1. **Understand the question.** If the learner writes in Chinese, or the question refers to the previous turn
   ("why is it clipped at zero?"), the model rewrites it as a standalone English question for retrieval.
   The answer still comes back in the learner's language.
2. **Find the concepts.** Concept names and aliases are matched in the question (for example "Eve",
   "SSR", "λ_comm"); if none match, the best-matching note is used.
3. **Retrieve.** Keyword search (BM25) and embedding search (`nomic-embed-text`) are fused by reciprocal rank.
   Six passages are kept: the notes of the asked concepts first, then the best passages, with a small bonus for
   passages that mention the asked concepts or their prerequisites.
4. **Build the learning path.** The prerequisites of the asked concepts, up to two steps back for beginners and
   one step for intermediate learners, minus what the learner has already mastered. The three most relevant are
   added as one-sentence definitions and listed basics first.
5. **Recall.** Episodes from earlier sessions are scored by importance (misconception 1.0, summary 0.8, quiz 0.7,
   question 0.5) x cosine similarity to the query x 2^(-age / 7 days); the best three above a similarity of 0.55 go
   into the prompt, with the instruction to correct a listed misunderstanding when it matters.
6. **Draft.** The model answers from the numbered sources only, tags each fact with its source ([S2]), explains
   the learning path first, gives the formula with the meaning of each symbol, links to the thesis project where
   the sources do, and ends with "Check yourself:".
7. **Reflect on the answer.** Deterministic checks (missing or invalid source tags, numbers not found in the sources) and a
   self-review in JSON (unsupported statements, wrong citations, missing points). If anything is found, the
   answer is revised once. The review continues the same conversation, so the local server reuses the cached
   prompt and the check costs about 1 s of prompt processing instead of 12 s.
8. **Remember and reflect on the learner.** The concepts covered and the turn are stored in the learner model.
   Every four turns, when a session ends (button, or a 30-minute pause in the web page) and after a wrong quiz
   answer, the model lists the misconceptions the learner's own messages show; they are stored as long-term
   episodes. The quiz mode writes a question from a note, grades the reply and updates the mastery of that concept.

## Run it

Requirements: Python 3.10+ with numpy, and [Ollama](https://ollama.com) with two models:

```bash
ollama pull qwen3:4b-instruct-2507-q4_K_M      # the tutor (2.4 GB)
ollama pull nomic-embed-text                   # embeddings (0.3 GB)
ollama serve                                   # if it is not already running

cd tutor
python -m commtutor serve                      # web page at http://127.0.0.1:8765
python -m commtutor chat --learner yang        # terminal chat; /quiz secrecy-rate, /concepts, /me
python -m commtutor ask "What is the secrecy rate?"
python -m commtutor graph                      # print the concept graph
```

Another model can be used with `TUTOR_MODEL=<ollama model>`. Learner profiles are stored in `data/learners/`.

## Evaluation

### Setup

- **Questions.** 52 single questions in five groups: 12 basics, 12 physical-layer security, 12 multi-agent RL,
  12 about the thesis research and 4 trap questions whose premise is false or whose answer is not in the thesis.
  13 of them are in Chinese. Each has 2–3 reference key points and the notes or thesis sections that contain
  the answer. A separate set of 12 two-turn dialogues has a second turn that only makes sense after the first
  ("why is it clipped at zero?"); 4 of them are in Chinese. The questions and key points were drafted by a
  separate model session that did not see the tutor code.
- **Variants.** All use the same tutor model (`qwen3:4b-instruct-2507`, 4-bit), greedy decoding with a fixed
  seed, and six passages:

  | Variant | What it adds |
  |---|---|
  | LLM only | The same tutoring instructions, no sources |
  | Plain RAG | Hybrid keyword + embedding search, six passages |
  | Graph RAG | The notes of the asked concepts and one-line definitions of missing prerequisites |
  | Graph RAG + self-check | The reflection step (the complete system) |

  Because decoding is deterministic, the first draft of "Graph RAG + self-check" is word for word the
  "Graph RAG" answer on all 52 questions, so the difference between the two is due to the self-check alone.
- **Grading.** A different, larger local model (`qwen2.5:7b`) reads each answer and decides, for each key point,
  whether the answer states it, and whether the answer contains a clear factual error. *Gold source retrieved* is
  the share of the reference notes and sections that were among the retrieved passages. *Unsupported number*
  is the deterministic check from the reflection step: a number in the answer that does not occur in the sources.
  Intervals are 95% bootstrap intervals over questions (5000 resamples); differences are paired on the same
  questions.

### Results

| Variant | Key points covered % | Answers with an error % | Gold source retrieved % | Answers with an unsupported number % | Answers citing a source | Time per answer (s) | Model calls |
|---|---|---|---|---|---|---|---|
| LLM only | 38 [31, 45] | 25 [13, 37] | – | – | – | 15 | 1.0 |
| Plain RAG | 64 [57, 71] | 4 [0, 10] | 64 [56, 72] | 10 [2, 17] | 38 / 52 | 47 | 1.2 |
| Graph RAG | 62 [55, 69] | 8 [2, 15] | 69 [62, 77] | 8 [2, 15] | 34 / 52 | 41 | 1.2 |
| Graph RAG + self-check | 62 [55, 69] | 8 [2, 15] | 69 [62, 77] | 6 [0, 13] | 51 / 52 | 58 | 3.1 |

Paired differences (percentage points, 95% interval; n is the number of questions the judge graded validly for both):

| Comparison | n | Key points covered | Answers with an error | Gold source retrieved |
|---|---|---|---|---|
| Plain RAG vs LLM only | 50 | +26 [+18, +34] | −21 [−33, −10] | +64 [+57, +72] |
| Graph RAG vs Plain RAG | 49 | −2 [−6, +3] | +4 [−4, +12] | +5 [−1, +11] |
| Self-check vs Graph RAG | 50 | 0 [−5, +5] | 0 [−6, +6] | 0 |
| Complete system vs LLM only | 51 | +24 [+16, +31] | −17 [−31, −4] | +69 [+62, +77] |

Key points covered % by question group:

| Variant | Basics (12) | PLS (12) | MARL (12) | Research (10–11) | Trap (4) |
|---|---|---|---|---|---|
| LLM only | 50 | 58 | 33 | 23 | 0 |
| Plain RAG | 78 | 69 | 61 | 60 | 25 |
| Graph RAG | 81 | 69 | 61 | 52 | 12 |
| Graph RAG + self-check | 78 | 67 | 61 | 54 | 25 |

**Follow-up questions** (12 dialogues, complete system, graded on the second turn):

| | Key points covered % | Gold source retrieved % |
|---|---|---|
| Without memory (the follow-up is searched as written) | 21 [6, 36] | 31 [14, 50] |
| With memory (the follow-up is rewritten using the previous turn) | 45 [38, 55] | 66 [57, 76] |
| Paired difference (n = 11) | +24 [+6, +41] | +34 [+12, +54] |

**Trap questions**, re-checked answer by answer with a stronger model (Claude Opus 5.5) because the judge model
often did not count a refusal as correct (see below): without sources the model invented a result for three of them (for example "the sum secrecy rate dropped
by about 15% with 10 agents", for an experiment that was never run) and, on the fourth, wrongly described the research
method. All three retrieval variants said, on all four,
that the sources do not report it. None of them corrected a false premise about which language model the research
used, because the passage naming the model was not retrieved.

**Personalization across sessions** (16 two-session scenarios, 3 days apart; 12 in which the learner shows a
misconception in session 1 and 4 controls in which the learner is right; session 2 asks a related question):

| Session-2 tutor | Reminds the learner of the earlier misconception (of 12) | Claims a misconception in a control (of 4) | Key points covered % (n = 15) | Recalled memories per answer |
|---|---|---|---|---|
| No long-term memory | 0 | 0 | 52 | 0.0 |
| Long-term recall, no learner reflection | 0 | 0 | 57 (+4 [−4, +13]) | 1.6 |
| Learner reflection + recall (complete system) | 12 | 1 | 50 (−2 [−16, +9]) | 2.9 |

Reminders and false claims were graded by reading all 48 answers (a phrase search for "Earlier you", "last time"
and Chinese equivalents agrees). The judge model could not grade this: it credited 10 of 12 answers *without*
long-term memory as addressing the misconception, because they state the correct idea, and it missed the false
claim. The learner reflection found the misconception in 12 of 12 scenarios but also recorded one in 1 of 4
controls (c04), and the session-2 answer then told a learner who was right that they had been wrong.
The prompt that makes the model act on a recalled misconception (repeat it after the question and ask for a
one-sentence reminder) was added after a first run on six scenarios, in which recall worked but none of the 18
answers mentioned the misconception; on the ten scenarios not seen before
that change, the result is the same (6 of 6 reminders, 1 of 4 false claims).

### What the numbers say

1. **Grounding in the course material is what helps.** Retrieval raises the key points covered from 38% to
   about 63% and lowers the share of answers with an error from 25% to 4–8%. The gain is largest on the thesis
   research questions, which the model cannot know, but it is also clear on the basics (50% → 78–81%).
2. **The concept graph did not measurably improve the answers.** Graph RAG retrieved the reference sources
   slightly more often (+5 points, interval includes zero) and covered the same key points as plain RAG. What it
   adds, a learning path and prerequisite definitions for beginners, is not something these key points measure;
   showing a learning benefit would need a study with learners.
3. **The self-check makes answers traceable, not more correct.** Answers citing a source go from 34 to 51 of 52,
   and answers with an unsupported number from 4 to 3, but key-point coverage and error rate do not change. It
   costs two extra model calls and about 17 s per answer.
4. **Memory matters for follow-ups.** Rewriting the follow-up with the previous turn doubles how often the right
   source is found and raises the key points covered from 21% to 45% (12 dialogues only).
   Across sessions, only learner reflection makes the long-term memory usable: recalled raw questions never led
   to a reminder, recalled misconceptions always did. The reminders do not raise the key points covered, and a
   wrong reflection is repeated to the learner with confidence.
5. **Speed.** On a 16 GB laptop an answer from the complete system takes about a minute, of which the self-check
   is about 17 s. The times were measured while other jobs shared the machine; that plain RAG was
   slower than graph RAG reflects the machine load, not the method. Per-call timings from the personalization
   run (48 answers, 8-bit attention cache, 66 s per answer): the draft reads about 3,500 prompt tokens at about
   170 tokens/s (21 s) and writes about 320 tokens at about 16.5 tokens/s (19 s); the review and the revision
   reuse the cached conversation (about 1 s of prompt reading each) and cost 7 s and 19.5 s (revision in 43 of
   48 answers); recalled memories add about 350 prompt tokens. Peak memory of a tutor run with its model
   server: 3.9 GB.

### Checking the judge

20 randomly chosen graded answers (58 key points) were re-graded with a stronger model (Claude Opus 5.5) reading
each answer against the key points. The judge agreed with that grading on
47 of 58 key points (81%) and on 16 of 20 error flags. Its mistakes were not random: the 5 key points it
credited wrongly were all in LLM-only answers (for example it credited "No, the gap is not due to
communication" to an answer that said "Yes, it is"), and the 6 it missed were all in retrieval answers (often an
answer that stated the point, or a correct refusal on a trap question). It also missed 3 clear errors in LLM-only
answers. So the judge, if anything, understates the gain from retrieval; the conclusions above hold, but the
exact percentages carry this noise. Three questions (q41–q43) and one dialogue (d09) got an unparseable grade
in some variants and are left out of those means.

### Limitations

- No learners took part. The evaluation measures the answers, not whether people learn better with the tutor;
  that needs a user study (with ethics approval), which was not done.
- 52 questions, 12 dialogues and 16 scenarios give wide intervals; differences of a few points cannot be resolved.
- The personalization scenarios use scripted learners.
- One run, one tutor model and one judge model; the judge is a 7B model with the biases described above.
- The questions were written by a model session, not collected from real students.

Reproduce (each step resumes where it stopped; needs the knowledge base and evaluation sets, which are not
included in this repository):

```bash
python eval/run_eval.py --variants llm_only plain_rag graph_rag full
python eval/run_eval.py --dialogues
python eval/judge.py --model qwen2.5:7b
python eval/summarize.py            # writes eval/results/summary.md
python eval/run_personal.py && python eval/judge_personal.py --model qwen2.5:7b
```

## Files

| Path | Content |
|---|---|
| `commtutor/kb.py` | Loads the notes and the thesis LaTeX (macros expanded, references resolved, tables kept as rows) and cuts them into passages |
| `commtutor/graph.py` | Concept graph: aliases, prerequisite DAG check, learning paths |
| `commtutor/retrieve.py` | BM25, embeddings, rank fusion, graph-enhanced retrieval |
| `commtutor/memory.py` | Learner profile |
| `commtutor/tutor.py` | The answer pipeline, reflection and quiz |
| `commtutor/llm.py` | Local model client with timing statistics |
| `commtutor/web.py`, `commtutor/static/index.html` | Web interface (standard library server) |
| `eval/run_eval.py`, `eval/judge.py`, `eval/summarize.py` | Generate answers, grade them, aggregate |
| `eval/retrieval_ablation.py` | Retrieval-only comparison of the retrieval modes |
| `eval/run_personal.py`, `eval/judge_personal.py` | Personalization study and its grading |
| `eval/plot_results.py` | Figure of key points and errors per variant |
| `docs/draw_graph.py` | Draws the concept graph |
| `docs/make_report_appendix.py` | Writes the report's appendix tables and prompts from the code |
