"""Knowledge base: concept notes (tutor/notes/*.md) and the thesis chapters (LaTeX), cut into chunks."""
import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTES_DIR = ROOT / "notes"
# The research report (CommFormer-PLS + CALIPER) is the learning material. A frozen copy is kept here so the
# knowledge base does not change when the thesis about the tutor is edited.
THESIS_DIR = ROOT / "corpus" / "research_report"
CHAPTERS = ["01_introduction", "02_background", "03_system_model", "04_commformer", "05_caliper",
            "06_caliper_results", "07_discussion", "08_conclusion"]


@dataclass
class Chunk:
    """One retrievable passage: a concept note, a piece of a thesis section, or a one-sentence background
    definition (source "brief", made by Retriever.brief). The Retriever fills `concepts` with the ids of
    the concepts the passage mentions."""
    id: str
    source: str            # "note" or "thesis"
    doc: str               # note id, or "thesis"
    title: str             # note title, or "Thesis 3.2 Channel Model"
    text: str
    concepts: list = field(default_factory=list)

    def cite_label(self):
        """Return the label shown with the passage in the prompt and the UI: "Note: <title>",
        "Background: <title>", or the thesis section title."""
        return {"note": f"Note: {self.title}", "brief": f"Background: {self.title}"}.get(self.source, self.title)


# ----------------------------------------------------------------------------------------------- notes
def parse_note(path):
    """Parse a concept note: front matter between '---' lines, then the Markdown body.
    Returns a dict of the front-matter fields ('[a, b]' becomes a list; aliases, prereqs and related are
    always lists; '#' starts a comment except on the title line) plus "body"."""
    raw = Path(path).read_text(encoding="utf-8")
    m = re.match(r"^---\n(.*?)\n---\n(.*)$", raw, re.S)
    if not m:
        raise ValueError(f"{path}: missing front matter")
    meta = {}
    for line in m.group(1).splitlines():
        line = line.split("#", 1)[0].rstrip() if not line.lstrip().startswith("title") else line.rstrip()
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        v = v.strip()
        if v.startswith("[") and v.endswith("]"):
            v = [x.strip().strip("'\"") for x in v[1:-1].split(",") if x.strip()]
        meta[k.strip()] = v
    for k in ("aliases", "prereqs", "related"):
        meta.setdefault(k, [])
        if isinstance(meta[k], str):
            meta[k] = [meta[k]] if meta[k] else []
    meta["body"] = m.group(2).strip()
    return meta


def load_notes(notes_dir=NOTES_DIR):
    """Parse every *.md file in `notes_dir` (sorted by file name) and return {note id: parsed note}."""
    notes = {}
    for p in sorted(Path(notes_dir).glob("*.md")):
        n = parse_note(p)
        notes[n["id"]] = n
    return notes


def note_chunks(notes):
    """Return one Chunk per note holding its whole body (blank-line runs collapsed), id "note:<note id>"."""
    out = []
    for nid, n in notes.items():
        body = re.sub(r"\n{3,}", "\n\n", n["body"])
        out.append(Chunk(id=f"note:{nid}", source="note", doc=nid, title=n["title"], text=body))
    return out


# ----------------------------------------------------------------------------------------------- thesis
def _braced(s, i):
    """Return (content, index after the closing brace) for the group that opens at s[i] == '{'."""
    depth = 0
    for j in range(i, len(s)):
        if s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
    return s[i + 1:], len(s)


def load_macros():
    """Collect the argument-free \\newcommand macros of the report from main.tex and macros/*.tex.
    Returns {name: replacement}; '{,}' (the digit-group separator, as in 3{,}365) becomes ','."""
    macros = {}
    srcs = [THESIS_DIR / "main.tex"] + sorted((THESIS_DIR / "macros").glob("*.tex"))
    for p in srcs:
        s = p.read_text(encoding="utf-8")
        for m in re.finditer(r"\\newcommand\{\\([A-Za-z]+)\}", s):
            j = m.end()
            if j < len(s) and s[j] == "{":
                val, _ = _braced(s, j)
                macros[m.group(1)] = val.replace("{,}", ",")
    return macros


def expand_macros(s, macros):
    """Replace every \\name (optionally followed by an empty {}) with its value from `macros`.
    Up to 3 passes, so macros that use other macros are expanded too."""
    names = sorted(macros, key=len, reverse=True)
    pat = re.compile(r"\\(" + "|".join(map(re.escape, names)) + r")(?![A-Za-z])(\{\})?")
    for _ in range(3):
        s2 = pat.sub(lambda m: macros[m.group(1)], s)
        if s2 == s:
            break
        s = s2
    return s


def strip_cmd(s, name, keep=True):
    """\\name{x} -> x (or removed), with nested braces."""
    out, i = [], 0
    key = "\\" + name + "{"
    while True:
        j = s.find(key, i)
        if j < 0:
            out.append(s[i:])
            return "".join(out)
        out.append(s[i:j])
        content, k = _braced(s, j + len(key) - 1)
        if keep:
            out.append(content)
        i = k


def number_labels(texts):
    """Map LaTeX labels to their printed numbers (chapters, sections, figures, tables, equations)."""
    labels = {}
    for ci, s in enumerate(texts, 1):
        sec = sub = fig = tab = eq = alg = 0
        for m in re.finditer(r"\\(chapter|section|subsection)\*?\{|\\begin\{(figure|sidewaysfigure|table|"
                             r"sidewaystable|equation|algorithm)\}|\\label\{([^}]*)\}", s):
            if m.group(1) == "section":
                sec += 1; sub = 0; cur = f"{ci}.{sec}"
            elif m.group(1) == "subsection":
                sub += 1; cur = f"{ci}.{sec}.{sub}"
            elif m.group(1) == "chapter":
                cur = f"{ci}"
            elif m.group(2) in ("figure", "sidewaysfigure"):
                fig += 1; cur = f"{ci}.{fig}"
            elif m.group(2) in ("table", "sidewaystable"):
                tab += 1; cur = f"{ci}.{tab}"
            elif m.group(2) == "equation":
                eq += 1; cur = f"({ci}.{eq})"
            elif m.group(2) == "algorithm":
                alg += 1; cur = f"{alg}"
            elif m.group(3):
                labels[m.group(3)] = cur
    return labels


def clean_latex(s, labels):
    """Turn LaTeX into plain text for retrieval: drop comments and algorithms, keep figure captions and
    table captions + rows, write equations as $$...$$, replace \\ref/\\eqref by the numbers in `labels`
    (from number_labels), drop citations and unwrap formatting commands such as \\emph."""
    # drop LaTeX comments: from a '%' that is not escaped as '\%' to the end of the line
    s = re.sub(r"(?<!\\)%.*", "", s)
    # figures: keep only the caption; tables: caption + rows
    def fig(m):
        """Replace a figure environment with "(Figure) <caption>", or with nothing if it has no caption."""
        cap = re.search(r"\\caption(\[[^\]]*\])?\{", m.group(0))
        if not cap:
            return ""
        c, _ = _braced(m.group(0), cap.end() - 1)
        return "\n\n(Figure) " + c + "\n\n"
    s = re.sub(r"\\begin\{(sideways)?figure\}.*?\\end\{(sideways)?figure\}", fig, s, flags=re.S)

    def tab(m):
        """Replace a table environment with "(Table) <caption>" and one "cell | cell | ..." line per row."""
        body = m.group(0)
        cap = re.search(r"\\caption(\[[^\]]*\])?\{", body)
        c = _braced(body, cap.end() - 1)[0] if cap else ""
        rows = []
        # skip the column spec such as {l|cc} (one nesting level allowed) and capture the tabular body
        for t in re.findall(r"\\begin\{tabular\}(?:\{(?:[^{}]|\{[^{}]*\})*\})(.*?)\\end\{tabular\}", body, re.S):
            t = re.sub(r"\\(toprule|midrule|bottomrule|hline)(\[[^\]]*\])?|\\cmidrule(\([^)]*\))?\{[^}]*\}", "", t)
            t = re.sub(r"\\multicolumn\{\d+\}\{[^}]*\}", "", t)
            for r in t.split("\\\\"):
                r = " | ".join(x.strip() for x in r.split("&"))
                if r.strip(" |"):
                    rows.append(r.strip())
        return "\n\n(Table) " + c + "\n" + "\n".join(rows) + "\n\n"
    s = re.sub(r"\\begin\{(sideways)?table\}.*?\\end\{(sideways)?table\}", tab, s, flags=re.S)
    s = re.sub(r"\\begin\{equation\}(.*?)\\end\{equation\}",
               lambda m: " $$" + re.sub(r"\\label\{[^}]*\}", "", m.group(1)).strip() + "$$ ", s, flags=re.S)
    s = re.sub(r"\\begin\{algorithm\}.*?\\end\{algorithm\}", "", s, flags=re.S)
    s = re.sub(r"(Eq\.|Eqs\.)?~?\\eqref\{([^}]*)\}", lambda m: (m.group(1) or "") + " " + labels.get(m.group(2), ""), s)
    s = re.sub(r"\\(?:auto)?ref\{([^}]*)\}", lambda m: labels.get(m.group(1), "?"), s)
    s = re.sub(r"~?\\cite[tp]?(\[[^\]]*\])?\{[^}]*\}", "", s)
    s = re.sub(r"\\label\{[^}]*\}", "", s)
    for c in ("emph", "textbf", "textit", "texttt", "textsc", "mbox", "text", "paragraph", "url", "footnote"):
        s = strip_cmd(s, c)
    s = re.sub(r"\\item(\[[^\]]*\])?", "\n- ", s)
    s = re.sub(r"\\(begin|end)\{(itemize|enumerate|aligned|center)\}(\[[^\]]*\])?", "", s)
    s = re.sub(r"\\(noindent|centering|small|footnotesize|medskip|smallskip|bigskip|newpage|clearpage)\b", "", s)
    s = s.replace("~", " ").replace("``", "\"").replace("''", "\"").replace("---", "—").replace("--", "–")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n[ \t]+", "\n", s)
    return s


def _split_words(text, target=180, hard=260):
    """Split text into chunks of about `target` words (normally at most `hard`): whole paragraphs are
    packed together, paragraphs longer than `hard` are first cut at sentence ends, and a last chunk under
    60 words is merged into the previous one. Returns a list of strings."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    pieces = []
    for p in paras:
        if len(p.split()) <= hard:
            pieces.append(p)
            continue
        cur = []
        # a sentence ends at '.', '!' or '?' followed by whitespace and a capital letter or '('
        for sent in re.split(r"(?<=[.!?])\s+(?=[A-Z(])", p):
            cur.append(sent)
            if len(" ".join(cur).split()) >= target:
                pieces.append(" ".join(cur)); cur = []
        if cur:
            pieces.append(" ".join(cur))
    chunks, cur = [], []
    for p in pieces:
        if cur and len(" ".join(cur + [p]).split()) > hard:
            chunks.append("\n\n".join(cur)); cur = []
        cur.append(p)
        if len(" ".join(cur).split()) >= target:
            chunks.append("\n\n".join(cur)); cur = []
    if cur:
        if chunks and len(" ".join(cur).split()) < 60:
            chunks[-1] += "\n\n" + "\n\n".join(cur)
        else:
            chunks.append("\n\n".join(cur))
    return chunks


def thesis_chunks():
    """Cut the frozen research report into Chunks: expand the macros, number the labels, split each
    chapter at \\section/\\subsection, clean the LaTeX and split each section into ~180-word pieces.
    Sections under 15 words are skipped; ids are "thesis:<section number>:<piece index>"."""
    macros = load_macros()
    raws = [expand_macros((THESIS_DIR / "chapters" / f"{c}.tex").read_text(encoding="utf-8"), macros)
            for c in CHAPTERS]
    labels = number_labels(raws)
    out = []
    for ci, raw in enumerate(raws, 1):
        title = _braced(raw, raw.index("\\chapter{") + len("\\chapter"))[0]
        parts = re.split(r"\\(section|subsection)\*?\{", raw)
        # parts: [chapter intro, kind, rest, kind, rest, ...]
        # the chapter intro is parts[0] after its first '}', i.e. after \chapter{...}
        secs = [(f"{ci}", title, parts[0].split("}", 1)[1] if "\\chapter{" in parts[0] else parts[0])]
        sec = sub = 0
        for kind, rest in zip(parts[1::2], parts[2::2]):
            # `rest` starts just after '\section{': re-add the '{' to read the title; the body follows its '}'
            name, k = _braced("{" + rest, 0)
            body = rest[k - 1:]
            if kind == "section":
                sec += 1; sub = 0; num = f"{ci}.{sec}"
            else:
                sub += 1; num = f"{ci}.{sec}.{sub}"
            secs.append((num, name, body))
        for num, name, body in secs:
            text = clean_latex(body, labels).strip()
            name = clean_latex(name, labels).strip()
            if len(text.split()) < 15:
                continue
            for j, piece in enumerate(_split_words(text)):
                out.append(Chunk(id=f"thesis:{num}:{j}", source="thesis", doc="thesis",
                                 title=f"Thesis {num} {name}", text=piece))
    return out


def build_chunks(notes=None, include_thesis=True):
    """Return the whole knowledge base as Chunks: one per note (loaded from notes/ if `notes` is None),
    plus the thesis chunks if `include_thesis`."""
    notes = load_notes() if notes is None else notes
    chunks = note_chunks(notes)
    if include_thesis:
        chunks += thesis_chunks()
    return chunks


def fingerprint(chunks):
    """Return a 16-hex-digit SHA-1 of all chunk ids and texts. It names the embedding cache file, so
    any change to the knowledge base leads to new embeddings."""
    h = hashlib.sha1()
    for c in chunks:
        h.update(c.id.encode()); h.update(c.text.encode())
    return h.hexdigest()[:16]


def dump(chunks, path):
    """Write the chunks to `path` as a JSON list with one dict per chunk (to inspect the knowledge base)."""
    Path(path).write_text(json.dumps([asdict(c) for c in chunks], ensure_ascii=False, indent=1), encoding="utf-8")
