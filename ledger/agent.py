"""Ask the ledger a question in plain words. Claude Sonnet 5.5 calls the graph queries as tools.

    python -m ledger.agent "Which GSM8K numbers for Llama-2-7B disagree, and why?"
    python -m ledger ask --topic long-context "Which RULER numbers disagree?"

Answer number gate: every number in the answer must appear in a tool result of this run. If one does not,
the answer is marked and the numbers are listed, so a reader never gets a number that the graph does not hold.
"""
from __future__ import annotations

import argparse
import json
import re
import sys

from . import queries as Q
from . import spend
from .llm import client as make_client

MODEL = "claude-sonnet-5-5"
MAX_STEPS = 8

SYSTEM = """You answer questions about benchmark results reported in machine learning papers.
The graph covers this topic: {area} (benchmarks: {benchmarks}). The data is a graph: papers report results; a result has a method or model,
a benchmark, a metric and a setup (shots, chain of thought, sampling, tool use). Two results for the same
method, benchmark and metric from two papers are linked as AGREES_WITH or DISAGREES_WITH (with the gap and the
setup fields that differ).

Rules:
- Use the tools. Give only numbers that a tool returned, written exactly as returned.
- Name the arXiv id of each paper you cite.
- If the tools return nothing useful, say so in one sentence. Do not guess.
- Keep the answer short: a few sentences or a small table."""

S = {"type": "string"}
S_NULL = {"anyOf": [{"type": "string"}, {"type": "null"}]}


def _tool(name: str, description: str, props: dict, required: list[str]) -> dict:
    return {"name": name, "description": description, "strict": True,
            "input_schema": {"type": "object", "properties": props, "required": required,
                             "additionalProperties": False}}


TOOLS = [
    _tool("datasets", "List the benchmarks in the ledger with their result counts.", {}, []),
    _tool("conflicts", "Pairs of papers that report different numbers for the same method, benchmark and metric, "
          "largest gap first. kind is explained, unclear or unexplained.",
          {"dataset": S_NULL, "kind": S_NULL}, ["dataset", "kind"]),
    _tool("best", "Highest reported numbers on one benchmark. metric null means the benchmark's most used metric.",
          {"dataset": S, "metric": S_NULL}, ["dataset", "metric"]),
    _tool("evidence", "Every number reported for a method or model (part of its name, for example 'llama-2-7b' "
          "or 'metamath'), with paper, table and setup.", {"method": S, "dataset": S_NULL}, ["method", "dataset"]),
    _tool("beats", "Head-to-head: tables that report method a and method b on one benchmark in the same table.",
          {"a": S, "b": S, "dataset": S}, ["a", "b", "dataset"]),
    _tool("origin", "The paper that proposes a method, its own number, and the numbers other papers give for it.",
          {"method": S, "dataset": S}, ["method", "dataset"]),
]


def run_tool(conn, name: str, args: dict) -> list[dict]:
    if name == "datasets":
        return Q.datasets(conn)
    if name == "conflicts":
        return Q.conflicts(conn, args.get("dataset"), args.get("kind"), 15)
    if name == "best":
        return Q.best(conn, args["dataset"], args.get("metric") or None, 10)
    if name == "evidence":
        return Q.evidence(conn, args["method"], args.get("dataset"))[:40]
    if name == "beats":
        return Q.beats(conn, args["a"], args["b"], args["dataset"])[:20]
    if name == "origin":
        return Q.origin(conn, args["method"], args["dataset"])[:20]
    raise ValueError(f"unknown tool {name}")


NUM = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?![\w])")


def numbers_not_in(answer: str, evidence: str) -> list[str]:
    """Numbers in the answer (2 or more digits, or with a decimal point) that no tool result holds."""
    have = set(NUM.findall(evidence))
    have |= {s.rstrip("0").rstrip(".") for s in have if "." in s}
    out = []
    for n in NUM.findall(answer):
        if len(n.replace(".", "")) < 2 and "." not in n:
            continue  # small counts such as "2 papers"
        if re.fullmatch(r"\d{4}", n) and 1990 < int(n) < 2100:
            continue  # years
        if n not in have and n.rstrip("0").rstrip(".") not in have:
            out.append(n)
    return out


def ask(question: str, conn=None, verbose: bool = False) -> dict:
    conn = conn or Q.connect()
    spend.check(0.10)
    client = make_client()
    t = Q.topic(conn)
    system = SYSTEM.format(area=t.get("area") or "", benchmarks=t.get("benchmarks") or "see the datasets tool")
    messages = [{"role": "user", "content": question}]
    evidence: list[str] = []
    for _ in range(MAX_STEPS):
        msg = client.messages.create(model=MODEL, max_tokens=4000, system=system, tools=TOOLS,
                                     output_config={"effort": "low"}, messages=messages)
        spend.record("agent", MODEL, msg.usage, note=question[:80])
        if msg.stop_reason == "refusal":
            return {"answer": "The model declined this question.", "unsupported_numbers": [], "tools": len(evidence)}
        messages.append({"role": "assistant", "content": msg.content})
        calls = [b for b in msg.content if b.type == "tool_use"]
        if msg.stop_reason != "tool_use" or not calls:
            break
        results = []
        for c in calls:
            try:
                out = json.dumps(run_tool(conn, c.name, c.input), default=str)
                err = False
            except Exception as e:  # noqa: BLE001 - give the error back to the model
                out, err = f"error: {e}", True
            evidence.append(out)
            if verbose:
                print(f"[tool] {c.name}({json.dumps(c.input)}) -> {out[:200]}", file=sys.stderr)
            results.append({"type": "tool_result", "tool_use_id": c.id, "content": out, "is_error": err})
        messages.append({"role": "user", "content": results})
    answer = "\n".join(b.text for b in msg.content if b.type == "text").strip()
    bad = numbers_not_in(answer, "\n".join(evidence))
    return {"answer": answer, "unsupported_numbers": bad, "tools": len(evidence)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question")
    ap.add_argument("--store")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    r = ask(a.question, Q.connect(a.store), a.verbose)
    print(r["answer"])
    if r["unsupported_numbers"]:
        print(f"\nWARNING: these numbers are not in any tool result: {', '.join(r['unsupported_numbers'])}")
    print(f"\n({r['tools']} tool calls; spent so far {spend.total():.4f} USD)", file=sys.stderr)


if __name__ == "__main__":
    main()
