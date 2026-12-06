"""Extract result rows from paper tables with Claude Haiku 5.5 (Message Batches API, half price).

Step 2 of the pipeline. Needs Claude_API_KEY (or ANTHROPIC_API_KEY). The topic (topic.json in the data folder)
says which area and benchmarks to read; the GSM8K demo is the default.

    python -m ledger.extract submit      # send one batch for all papers not yet extracted
    python -m ledger.extract collect     # wait for the batch, write data/results_raw.jsonl
    python -m ledger.extract one 2309.12284   # one paper, direct call (for checks)

Every number is checked against the LaTeX of its table: a number that is not in the table text is
kept but marked `in_source: false`, and the graph loader drops it.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

from .llm import client as make_client
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request

from . import spend
from . import topic as T
from .paths import DATA

MODEL = os.environ.get("LEDGER_EXTRACT_MODEL", "claude-haiku-5-5")
# A second model writes to its own files, so the Haiku rows stay as they are (e.g. results_raw.opus.jsonl).
_TAG = "" if MODEL == "claude-haiku-5-5" else "." + MODEL.split("-")[1]
PAPERS = DATA / "papers.jsonl"
OUT = DATA / f"results_raw{_TAG}.jsonl"
BATCH_STATE = DATA / f"batch_state{_TAG}.json"
MAX_TOKENS = int(os.environ.get("LEDGER_MAX_TOKENS", "16000"))  # 32000 for the retry of long papers

S = {"type": "string"}
S_NULL = {"anyOf": [{"type": "string"}, {"type": "null"}]}
I_NULL = {"anyOf": [{"type": "integer"}, {"type": "null"}]}
B_NULL = {"anyOf": [{"type": "boolean"}, {"type": "null"}]}

ROW = {
    "type": "object",
    "properties": {
        "table_n": {"type": "integer", "description": "n of the table the number is in"},
        "row_label": {**S, "description": "the row (or column) label as written in the table"},
        "base_model": {**S_NULL, "description": "the underlying LLM with its size, e.g. 'Llama-2-7B', 'GPT-4', 'Mistral-7B'; null if the system is not built on an LLM"},
        "technique": {**S_NULL, "description": "prompting, training or system method, e.g. 'CoT', 'Self-Consistency', 'SFT', 'RAG', 'BM25', or the paper's own method name; null for the plain model"},
        "is_this_paper": {"type": "boolean", "description": "true if the row is the method this paper proposes"},
        "dataset": {**S, "description": "benchmark name as written, e.g. 'GSM8K', 'MMLU', 'RULER', 'HotpotQA'"},
        "metric": {**S, "description": "as written, e.g. 'accuracy', 'pass@1', 'maj@64', 'exact match', 'F1', 'nDCG@10'"},
        "value": {"type": "number", "description": "the number exactly as printed in the table"},
        "shots": {**I_NULL, "description": "number of in-context examples (0 for zero-shot); null if not stated"},
        "cot": {**B_NULL, "description": "chain-of-thought answers; null if not stated"},
        "sampling": {**S_NULL, "description": "'greedy', 'maj@k', 'best-of-n', 'pass@k' etc.; null if not stated"},
        "tool_use": {**B_NULL, "description": "uses a code interpreter or a calculator"},
        "setting": {**S_NULL, "description": "another test condition that changes the number, as written: context length, memory or token budget, retriever, data split, resolution; null if none"},
        "source_note": {**S_NULL, "description": "if the table says the number is copied from another paper (a \\cite key, a dagger note, 'reported in'), the cite key or note; else null"},
    },
    "required": ["table_n", "row_label", "base_model", "technique", "is_this_paper", "dataset", "metric",
                 "value", "shots", "cot", "sampling", "tool_use", "setting", "source_note"],
    "additionalProperties": False,
}
SCHEMA = {
    "type": "object",
    "properties": {
        "proposed_method": {**S_NULL, "description": "short name of the method this paper proposes; null if it proposes none (e.g. a survey or an evaluation study)"},
        "results": {"type": "array", "items": ROW},
    },
    "required": ["proposed_method", "results"],
    "additionalProperties": False,
}

SYSTEM_TEMPLATE = """You extract benchmark results from the LaTeX tables of machine learning papers.
The area is {area}.{benchmarks}

Rules:
- Give one result per (row, benchmark, metric) cell that holds a number for a benchmark of this area. Skip other benchmarks, averages, and cells with no number.
- Copy each value exactly as printed (56.8 stays 56.8; do not convert 0.568 to 56.8). Strip bold, underline, colors, \\pm parts and arrows.
- Do not compute, round or guess a number. If you cannot read a cell, skip it.
- Read the caption, the column headers and multi-row labels to fill shots, cot, sampling, tool_use and setting. Use null when the table does not say.
- base_model is the LLM that produces the answer, with its size when the table gives it.
- At most 150 results per paper. Prefer the main results table when there are more."""


def system_prompt(topic: dict) -> str:
    names = [b["name"] for b in topic.get("benchmarks", [])]
    extra = ""
    if names and topic.get("profile") != "math":
        extra = "\nBenchmarks of this area include: " + ", ".join(names) + "."
        if topic.get("accept_other_benchmarks"):
            extra += " Other benchmarks of the same area also count."
    return SYSTEM_TEMPLATE.format(area=topic["area"], benchmarks=extra)


TOPIC = T.load(DATA)
SYSTEM = system_prompt(TOPIC)


def _user_text(p: dict) -> str:
    parts = [f"Paper: {p['title']} (arXiv {p['arxiv_id']})", f"Abstract: {p['abstract'][:1500]}", ""]
    for t in p["tables"]:
        parts.append(f"=== Table n={t['n']} label={t['label'] or '-'} ===\n{t['latex']}")
    return "\n".join(parts)


def _params(p: dict) -> dict:
    return {
        "model": MODEL,
        "max_tokens": MAX_TOKENS,
        "system": SYSTEM,
        "messages": [{"role": "user", "content": _user_text(p)}],
        "output_config": {"format": {"type": "json_schema", "schema": SCHEMA}, "effort": "low"},
    }


def _papers() -> list[dict]:
    """One entry per arXiv id (a batch refuses two requests with the same custom_id)."""
    out: dict[str, dict] = {}
    for line in PAPERS.read_text().splitlines():
        if line.strip():
            p = json.loads(line)
            out.setdefault(p["arxiv_id"], p)
    return list(out.values())


def _done_ids() -> set[str]:
    if not OUT.exists():
        return set()
    return {json.loads(l)["arxiv_id"] for l in OUT.read_text().splitlines() if l.strip()}


def _num_strings(v: float) -> list[str]:
    s = repr(float(v))
    out = {s, s.rstrip("0").rstrip(".")}
    if float(v).is_integer():
        out.add(str(int(v)))
    for d in (1, 2, 3):
        out.add(f"{v:.{d}f}")
    return [x for x in out if x]


def in_source(value: float, latex: str) -> bool:
    """True when the printed number appears in the table text (not as part of a longer number)."""
    for s in _num_strings(value):
        if re.search(rf"(?<![\d.]){re.escape(s)}(?![\d])", latex):
            return True
    return False


def _write(p: dict, parsed: dict, usage: dict, how: str) -> int:
    tables = {t["n"]: t for t in p["tables"]}
    rows = []
    for r in parsed.get("results", []):
        t = tables.get(r["table_n"])
        r["in_source"] = bool(t and in_source(r["value"], t["latex"]))
        rows.append(r)
    with OUT.open("a") as fh:
        fh.write(json.dumps({"arxiv_id": p["arxiv_id"], "proposed_method": parsed.get("proposed_method"),
                             "results": rows, "usage": usage, "how": how}) + "\n")
    return len(rows)


def estimate_usd(papers: list[dict]) -> float:
    chars = sum(len(_user_text(p)) + len(SYSTEM) for p in papers)
    in_tok = chars / 3.2
    out_tok = 5000 * len(papers)  # generous: results JSON plus thinking
    return spend.cost(MODEL, {"input_tokens": in_tok, "output_tokens": out_tok}, batch=True)


def cmd_submit(limit: int | None, ids: list[str] | None = None) -> None:
    todo = [p for p in _papers() if p["tables"] and p["arxiv_id"] not in _done_ids()]
    if ids:
        want = set(ids)
        todo = [p for p in todo if p["arxiv_id"] in want]
    if limit:
        todo = todo[:limit]
    est = estimate_usd(todo)
    spend.check(est)
    client = make_client()
    batch = client.messages.batches.create(requests=[
        Request(custom_id=p["arxiv_id"].replace(".", "_"), params=MessageCreateParamsNonStreaming(**_params(p)))
        for p in todo
    ])
    BATCH_STATE.write_text(json.dumps({"id": batch.id, "n": len(todo), "estimate_usd": est}))
    print(f"batch {batch.id}: {len(todo)} papers, estimate {est:.3f} USD (spent so far {spend.total():.3f})")


def cmd_collect() -> None:
    state = json.loads(BATCH_STATE.read_text())
    client = make_client()
    while True:
        b = client.messages.batches.retrieve(state["id"])
        if b.processing_status == "ended":
            break
        print(f"status {b.processing_status}: {b.request_counts}")
        time.sleep(30)
    by_id = {p["arxiv_id"].replace(".", "_"): p for p in _papers()}
    done = _done_ids()
    ok = bad = rows = 0
    for res in client.messages.batches.results(state["id"]):
        p = by_id[res.custom_id]
        if res.result.type != "succeeded":
            bad += 1
            print(f"{p['arxiv_id']}: {res.result.type}")
            continue
        msg = res.result.message
        usage = msg.usage.model_dump()
        spend.record("extract", MODEL, usage, batch=True, note=p["arxiv_id"])
        if p["arxiv_id"] in done:
            continue
        text = next((c.text for c in msg.content if c.type == "text"), "")
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            bad += 1
            print(f"{p['arxiv_id']}: bad JSON (stop {msg.stop_reason})")
            continue
        rows += _write(p, parsed, usage, "batch")
        ok += 1
    print(f"collected: {ok} papers, {rows} results, {bad} failed; spent {spend.total():.4f} USD")


def cmd_one(aid: str) -> None:
    p = next(p for p in _papers() if p["arxiv_id"] == aid)
    spend.check(0.05)
    client = make_client()
    msg = client.messages.create(**_params(p))
    spend.record("extract-one", MODEL, msg.usage, note=aid)
    parsed = json.loads(next(c.text for c in msg.content if c.type == "text"))
    n = _write(p, parsed, msg.usage.model_dump(), "direct")
    print(f"{aid}: {n} results; stop={msg.stop_reason}; spent {spend.total():.4f} USD")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("submit")
    s.add_argument("--limit", type=int)
    s.add_argument("--ids", help="file with one arXiv id per line: send only these papers")
    sub.add_parser("collect")
    o = sub.add_parser("one")
    o.add_argument("arxiv_id")
    sub.add_parser("estimate")
    a = ap.parse_args()
    if a.cmd == "submit":
        ids = [l.strip() for l in open(a.ids) if l.strip()] if a.ids else None
        cmd_submit(a.limit, ids)
    elif a.cmd == "collect":
        cmd_collect()
    elif a.cmd == "one":
        cmd_one(a.arxiv_id)
    else:
        todo = [p for p in _papers() if p["tables"]]
        print(f"{len(todo)} papers, estimate {estimate_usd(todo):.3f} USD")


if __name__ == "__main__":
    sys.exit(main())
