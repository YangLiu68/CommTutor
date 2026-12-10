"""Small client for a local Ollama server: chat, embeddings and timing statistics."""
import json
import os
import time
import urllib.request

import numpy as np

HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
GEN_MODEL = os.environ.get("TUTOR_MODEL", "qwen3:4b-instruct-2507-q4_K_M")
EMB_MODEL = os.environ.get("TUTOR_EMBED", "nomic-embed-text")

STATS = []            # one entry per generation call, read by the evaluation for latency numbers


def _post(path, body, timeout=900):
    """POST a JSON body to the Ollama server at `path` and return its decoded JSON reply."""
    req = urllib.request.Request(HOST + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def chat(messages, model=None, temperature=0.0, json_mode=False, max_tokens=700, num_ctx=8192, seed=0,
         tag=""):
    """One chat completion. Greedy decoding with a fixed seed so runs are repeatable."""
    model = model or GEN_MODEL
    body = {"model": model, "messages": messages, "stream": False, "keep_alive": "60s",
            "options": {"temperature": temperature, "seed": seed, "num_predict": max_tokens,
                        "num_ctx": num_ctx}}
    if json_mode:
        body["format"] = "json"
    t0 = time.time()
    out = _post("/api/chat", body)
    wall = time.time() - t0
    # Ollama reports durations in nanoseconds; convert them to seconds
    st = {"tag": tag, "model": model, "wall_s": round(wall, 3),
          "prompt_tokens": out.get("prompt_eval_count", 0), "output_tokens": out.get("eval_count", 0),
          "prompt_s": out.get("prompt_eval_duration", 0) / 1e9, "output_s": out.get("eval_duration", 0) / 1e9,
          "load_s": out.get("load_duration", 0) / 1e9}
    STATS.append(st)
    return out["message"]["content"].strip(), st


def chat_json(messages, **kw):
    """Chat in JSON mode; returns a dict ({} if the model's output does not parse)."""
    text, st = chat(messages, json_mode=True, **kw)
    try:
        return json.loads(text), st
    except json.JSONDecodeError:
        return {}, st


def embed(texts, kind="document", model=None, batch=32):
    """L2-normalized embeddings. nomic-embed-text expects a task prefix on every input."""
    model = model or EMB_MODEL
    prefix = "search_document: " if kind == "document" else "search_query: "
    vecs = []
    for i in range(0, len(texts), batch):
        out = _post("/api/embed", {"model": model, "input": [prefix + t for t in texts[i:i + batch]],
                                   "keep_alive": "60s"})
        vecs.extend(out["embeddings"])
    v = np.asarray(vecs, dtype=np.float32)
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)


def unload(*models):
    """Free the RAM of loaded models (the Mac is shared)."""
    for m in models or (GEN_MODEL, EMB_MODEL):
        try:
            _post("/api/generate", {"model": m, "keep_alive": 0}, timeout=60)
        except Exception:
            pass
