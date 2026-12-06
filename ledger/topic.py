"""A topic: one question, one arXiv search, one set of benchmarks, one graph.

Each topic lives in its own folder with its own files:

    topics/<slug>/topic.json         the plan (question, arXiv query, benchmarks, profile)
    topics/<slug>/papers.jsonl       step 1 output
    topics/<slug>/results_raw.jsonl  step 2 output
    topics/<slug>/ledger.rl          step 3 output: the Relate store

The GSM8K demo is the topic in `data/` (data/topic.json). A folder with no topic.json is read as the GSM8K demo,
so old data folders work as before.

Profiles:
    general   name rules that work for any benchmark: the topic's benchmark list and aliases, plain metric names
    math      the extra rules of the GSM8K demo (math benchmark list, named math models, top-1 scores merged)
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOPICS = ROOT / "topics"

MATH_AREA = ("math word-problem reasoning of language models (GSM8K, MATH, MATH-500, SVAMP, ASDiv, AQuA, MAWPS "
             "and similar)")

GSM8K_DEMO = {
    "slug": "gsm8k",
    "title": "Math reasoning (GSM8K demo)",
    "question": "Which reported results for language models on math word problems (GSM8K and similar) agree, "
                "and which do not?",
    "area": MATH_AREA,
    "arxiv_query": "abs:GSM8K",
    "since": "20230101",
    "profile": "math",
    "benchmarks": [
        {"name": "GSM8K", "aliases": ["GSM-8K", "GSM 8K"]},
        {"name": "MATH", "aliases": ["MATH-500", "Competition MATH"]},
        {"name": "SVAMP", "aliases": []}, {"name": "ASDiv", "aliases": []},
        {"name": "AQuA", "aliases": ["AQuA-RAT"]}, {"name": "MAWPS", "aliases": []},
        {"name": "Minerva", "aliases": []},
    ],
    "accept_other_benchmarks": False,
}


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:40] or "topic"


def folder(slug: str) -> Path:
    """The data folder of a topic. 'gsm8k' (the demo) is data/."""
    if slug in ("gsm8k", "demo"):
        return ROOT / "data"
    return TOPICS / slugify(slug)


def load(data_dir: Path) -> dict:
    f = Path(data_dir) / "topic.json"
    if f.exists():
        t = json.loads(f.read_text())
        return {**{k: v for k, v in GSM8K_DEMO.items() if k in ("since",)}, "profile": "general",
                "accept_other_benchmarks": False, "benchmarks": [], **t}
    return dict(GSM8K_DEMO)


def save(data_dir: Path, t: dict) -> Path:
    Path(data_dir).mkdir(parents=True, exist_ok=True)
    f = Path(data_dir) / "topic.json"
    f.write_text(json.dumps(t, indent=1) + "\n")
    return f


def table_keywords(t: dict) -> re.Pattern | None:
    """A regex that keeps the tables that name a benchmark of the plan. None (no names) keeps every table with numbers."""
    if t.get("profile") == "math":
        return re.compile(r"gsm[\s\-_]?8k|\bmath\b|math[\s\-_]?500|svamp|asdiv|aqua|mawps|minerva", re.I)
    names = [n for b in t.get("benchmarks", []) for n in [b["name"], *b.get("aliases", [])] if n and n.isascii()]
    if not names:
        return None
    parts = []
    for n in sorted(set(names), key=len, reverse=True):
        # 'LongBench' also matches 'Long-Bench', 'Long Bench' and 'long\_bench' in LaTeX
        chars = [re.escape(c) for c in re.sub(r"[\s\-_]+", "", n)]
        parts.append(r"[\s\-_\\]*".join(chars))
    return re.compile("|".join(parts), re.I)


def list_topics() -> list[dict]:
    out = []
    for d in [ROOT / "data", *sorted(TOPICS.glob("*/"))]:
        if not d.is_dir():
            continue
        t = load(d)
        stats = d / "graph_stats.json"
        out.append({"slug": t["slug"], "title": t.get("title", ""), "folder": str(d.relative_to(ROOT)),
                    "graph": "yes" if (d / "ledger.rl").exists() else "no",
                    **({k: v for k, v in json.loads(stats.read_text()).items() if k in ("papers", "results", "disagrees")}
                       if stats.exists() else {})})
    return out
