"""Build and ask a results ledger for any topic. The GSM8K demo is the default graph.

Build a new graph (needs a key; about 0.20 USD for 60 papers):
    python -m ledger build "long-context retrieval benchmarks" --slug long-context --max 60

Ask a graph (no key; --topic <slug> picks a graph under topics/, the default is the GSM8K demo):
    python -m ledger topics
    python -m ledger --topic long-context stats
    python -m ledger stats
    python -m ledger conflicts [--dataset GSM8K] [--kind unexplained]
    python -m ledger best GSM8K [--metric accuracy]
    python -m ledger evidence llama-2-7b [--dataset GSM8K]
    python -m ledger beats wizardmath llama-2 GSM8K
    python -m ledger origin metamath GSM8K

Ask in plain words (needs a key; Claude Sonnet 5.5 calls the queries above):
    python -m ledger ask "Which GSM8K numbers for Llama-2-7B disagree, and why?"
    python -m ledger ask --topic long-context "Which RULER numbers disagree, and why?"
"""
from __future__ import annotations

import argparse
import json
import sys

from . import queries as Q
from . import topic as T


def store_for(topic: str | None, store: str | None):
    if store:
        return store
    if topic:
        f = T.folder(topic) / "ledger.rl"
        if not f.exists():
            raise SystemExit(f"no graph for topic {topic!r} ({f}); build it with: python -m ledger build ...")
        return f
    return None


def show(rows: list[dict], as_json: bool) -> None:
    if as_json:
        print(json.dumps(rows, indent=1, default=str))
        return
    if not rows:
        print("0 rows")
        return
    cols = list(rows[0])
    w = {c: min(40, max(len(c), *(len(str(r[c])) for r in rows))) for c in cols}
    print("  ".join(c.ljust(w[c]) for c in cols))
    for r in rows:
        print("  ".join(str(r[c])[:40].ljust(w[c]) for c in cols))
    print(f"{len(rows)} rows")


def main() -> None:
    argv = sys.argv[1:]
    if argv[:1] == ["build"]:
        from .build import main as build_main
        return build_main(argv[1:])
    ap = argparse.ArgumentParser(prog="python -m ledger", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--store", help="path of a Relate store (default: the GSM8K demo, data/ledger.rl)")
    ap.add_argument("--topic", help="slug of a topic built with 'python -m ledger build'")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build", help="build a new graph for a topic (see: python -m ledger build --help)")
    sub.add_parser("topics", help="list the graphs")
    sub.add_parser("topic", help="what the graph covers")
    sub.add_parser("stats")
    sub.add_parser("datasets")
    c = sub.add_parser("conflicts"); c.add_argument("--dataset"); c.add_argument("--kind"); c.add_argument("--limit", type=int, default=20)
    b = sub.add_parser("best"); b.add_argument("dataset"); b.add_argument("--metric", help="default: the most used metric"); b.add_argument("--limit", type=int, default=10)
    e = sub.add_parser("evidence"); e.add_argument("method"); e.add_argument("--dataset")
    v = sub.add_parser("beats"); v.add_argument("a"); v.add_argument("b"); v.add_argument("dataset")
    o = sub.add_parser("origin"); o.add_argument("method"); o.add_argument("dataset")
    k = sub.add_parser("ask", help="a question in plain words (needs a key)"); k.add_argument("question")
    k.add_argument("--topic", dest="ask_topic"); k.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "topics":
        return show(T.list_topics(), a.json)
    store = store_for(getattr(a, "ask_topic", None) or a.topic, a.store)
    conn = Q.connect(store)
    if a.cmd == "ask":
        from .agent import ask
        from . import spend
        r = ask(a.question, conn, a.verbose)
        print(r["answer"])
        if r["unsupported_numbers"]:
            print(f"\nWARNING: these numbers are not in any tool result: {', '.join(r['unsupported_numbers'])}")
        print(f"\n({r['tools']} tool calls; spent so far {spend.total():.4f} USD)", file=sys.stderr)
        return
    rows = {
        "topic": lambda: [Q.topic(conn)],
        "datasets": lambda: Q.datasets(conn),
        "stats": lambda: Q.stats(conn),
        "conflicts": lambda: Q.conflicts(conn, a.dataset, a.kind, a.limit),
        "best": lambda: Q.best(conn, a.dataset, a.metric, a.limit),
        "evidence": lambda: Q.evidence(conn, a.method, a.dataset),
        "beats": lambda: Q.beats(conn, a.a, a.b, a.dataset),
        "origin": lambda: Q.origin(conn, a.method, a.dataset),
    }[a.cmd]()
    show(rows, a.json)


if __name__ == "__main__":
    main()
