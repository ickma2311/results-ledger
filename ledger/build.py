"""Build a new ledger graph for any topic or question, in one command.

    python -m ledger build "long-context retrieval benchmarks for LLMs" --max 60
    python -m ledger build "Which RULER and LongBench results disagree?" --slug long-context --max 60
    python -m ledger build "code generation" --query 'abs:HumanEval OR abs:MBPP' --benchmarks "HumanEval,MBPP"

Steps (each one prints its count; the command stops at the first step that gives 0):
    0. plan     Claude Haiku 5.5 turns the question into an arXiv query, a benchmark list with aliases and a
                one-line area (topics/<slug>/topic.json). Skipped when you give --query and --benchmarks.
                Edit topic.json and run again to change the plan; an existing plan is kept unless --replan.
    1. fetch    arXiv search + LaTeX source + the result tables that name a benchmark of the plan
    2. extract  Claude Haiku 5.5 reads the tables (Message Batches, half price). Stops if the estimate is above
                --max-usd (default 1.00) or the total spend would pass the cap in ledger/spend.py.
    3. graph    a new Relate store topics/<slug>/ledger.rl, with the same model and conflict check as the demo

Then ask it:  python -m ledger --topic <slug> conflicts    python -m ledger ask --topic <slug> "<question>"
The GSM8K demo graph (data/ledger.rl) is not touched.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from . import spend
from . import topic as T

PLAN_MODEL = "claude-haiku-5-5"

S = {"type": "string"}
PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {**S, "description": "short title of the topic, at most 6 words"},
        "area": {**S, "description": "one line that names the research area and the kind of results, e.g. "
                                    "'long-context retrieval of language models (RULER, LongBench, Needle in a Haystack and similar)'"},
        "arxiv_query": {**S, "description": "arXiv API search query that finds papers with result tables on these "
                                           "benchmarks, e.g. 'abs:RULER OR abs:LongBench OR abs:\"needle in a haystack\"'"},
        "benchmarks": {"type": "array", "items": {
            "type": "object",
            "properties": {"name": {**S, "description": "the usual name of the benchmark"},
                           "aliases": {"type": "array", "items": S,
                                       "description": "other spellings of the same benchmark; never a new version or another benchmark"}},
            "required": ["name", "aliases"], "additionalProperties": False}},
        "accept_other_benchmarks": {"type": "boolean", "description": "true when the question is about an area "
                                    "and other benchmarks of that area also count; false when it names benchmarks"},
    },
    "required": ["title", "area", "arxiv_query", "benchmarks", "accept_other_benchmarks"],
    "additionalProperties": False,
}

PLAN_SYSTEM = """You plan a search for benchmark results in machine learning papers on arXiv.
From the user's topic or question, give:
- the benchmarks the question is about (3 to 12), each with the aliases that papers use in their tables;
- an arXiv API query (fields abs: and ti:, operators OR and AND, phrases in double quotes) that finds papers
  reporting results on those benchmarks. Prefer benchmark names in abs: over general words: papers name the
  benchmarks they report in their abstracts. Keep the query short (at most 6 terms).
- a one-line area description.
Aliases are only other spellings of the SAME benchmark (case, hyphens, a short name). A new version
(LongBench v2), a subset, or another benchmark with a similar name is its own entry, never an alias.
Use only benchmarks that exist and that you know. Do not invent names."""


def plan(question: str) -> dict:
    from .llm import client as make_client
    spend.check(0.02)
    client = make_client()
    msg = client.messages.create(
        model=PLAN_MODEL, max_tokens=3000, system=PLAN_SYSTEM,
        messages=[{"role": "user", "content": question}],
        output_config={"format": {"type": "json_schema", "schema": PLAN_SCHEMA}, "effort": "low"})
    spend.record("plan", PLAN_MODEL, msg.usage, note=question[:80])
    return json.loads(next(c.text for c in msg.content if c.type == "text"))


def _step(name: str, module: str, args: list[str], data: Path) -> str:
    print(f"\n== {name} ==", flush=True)
    # 32000 output tokens: with 16000, 15 of 57 long-context papers (many tables) were cut off
    env = {"LEDGER_MAX_TOKENS": "32000", **os.environ, "LEDGER_DATA": str(data), "LEDGER_STORE": str(data / "ledger.rl")}
    p = subprocess.run([sys.executable, "-m", module, *args], env=env, cwd=T.ROOT,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines = p.stdout.strip().splitlines()
    for l in lines[-8:] if len(lines) > 8 else lines:
        print(l)
    if p.returncode != 0:
        raise SystemExit(f"step {name} failed (exit {p.returncode})")
    return p.stdout


def _count(path: Path, pred=lambda d: True) -> int:
    if not path.exists():
        return 0
    return sum(1 for l in path.read_text().splitlines() if l.strip() and pred(json.loads(l)))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m ledger build", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question", help="a topic or a question in plain words")
    ap.add_argument("--slug", help="folder name under topics/ (default: from the question)")
    ap.add_argument("--query", help="arXiv query; skips the plan step when given with --benchmarks")
    ap.add_argument("--benchmarks", help="comma-separated benchmark names")
    ap.add_argument("--max", type=int, default=100, help="papers to search for (default 100)")
    ap.add_argument("--since", default="20230101", help="first submission day, YYYYMMDD")
    ap.add_argument("--max-usd", type=float, default=1.00, help="stop before extraction if the estimate is higher")
    ap.add_argument("--replan", action="store_true", help="make a new plan even if topic.json exists")
    ap.add_argument("--plan-only", action="store_true", help="write topic.json and stop")
    a = ap.parse_args(argv)

    slug = T.slugify(a.slug or a.question)
    if slug in ("gsm8k", "demo"):
        raise SystemExit("'gsm8k' is the demo in data/; give another --slug")
    data = T.folder(slug)
    have = (data / "topic.json").exists()

    # 0. plan
    if have and not a.replan:
        t = T.load(data)
        print(f"plan: kept {data / 'topic.json'} (use --replan for a new one)")
    else:
        if a.query and a.benchmarks:
            p = {"title": a.question[:60], "area": a.question, "arxiv_query": a.query,
                 "benchmarks": [{"name": b.strip(), "aliases": []} for b in a.benchmarks.split(",") if b.strip()],
                 "accept_other_benchmarks": False}
        else:
            p = plan(a.question)
            if a.query:
                p["arxiv_query"] = a.query
            if a.benchmarks:
                p["benchmarks"] = [{"name": b.strip(), "aliases": []} for b in a.benchmarks.split(",") if b.strip()]
        t = {"slug": slug, "question": a.question, "since": a.since, "profile": "general", **p}
        T.save(data, t)
        print(f"plan: wrote {data / 'topic.json'}")
    print(f"  area:       {t['area']}\n  query:      {t['arxiv_query']}\n"
          f"  benchmarks: {', '.join(b['name'] for b in t['benchmarks'])}"
          f"{' (+ others of the area)' if t.get('accept_other_benchmarks') else ''}")
    if not t["benchmarks"] and not t.get("accept_other_benchmarks"):
        raise SystemExit("plan has 0 benchmarks: add some to topic.json or use --benchmarks")
    if a.plan_only:
        return

    # 1. fetch
    _step("fetch", "ledger.fetch", ["--max", str(a.max), "--since", t.get("since", a.since)], data)
    n_tab = _count(data / "papers.jsonl", lambda p: bool(p["tables"]))
    print(f"papers with result tables: {n_tab}")
    if not n_tab:
        raise SystemExit("0 papers with result tables: change arxiv_query or the benchmarks in topic.json")

    # 2. extract
    out = _step("estimate", "ledger.extract", ["estimate"], data)
    est = float(out.split("estimate")[-1].split()[0])
    if est > a.max_usd:
        raise SystemExit(f"estimate {est:.2f} USD > --max-usd {a.max_usd:.2f}: use a smaller --max or a higher --max-usd")
    done = _count(data / "results_raw.jsonl")
    if done < n_tab:
        _step("extract (submit)", "ledger.extract", ["submit"], data)
        _step("extract (collect)", "ledger.extract", ["collect"], data)
    n_rows = sum(len(json.loads(l)["results"]) for l in (data / "results_raw.jsonl").read_text().splitlines() if l.strip())
    print(f"extracted rows: {n_rows}")
    if not n_rows:
        raise SystemExit("0 result rows extracted")

    # 3. graph
    _step("graph", "ledger.build_graph", [], data)
    stats = json.loads((data / "graph_stats.json").read_text())
    if not stats.get("results"):
        raise SystemExit("0 results in the graph: check the benchmark names in topic.json")
    print(f"\ngraph {data / 'ledger.rl'}: {stats['papers']} papers, {stats['results']} results, "
          f"{stats['disagrees']} conflicts ({stats['unexplained']} unexplained). Spent so far {spend.total():.3f} USD.")
    print(f"next:  python -m ledger --topic {slug} conflicts\n"
          f"       python -m ledger ask --topic {slug} \"{a.question}\"\n"
          f"       python -m ledger.web.server --topic {slug}")


if __name__ == "__main__":
    main()
