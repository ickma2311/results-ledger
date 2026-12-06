"""Ask the results ledger. No API key needed.

    python -m ledger stats
    python -m ledger conflicts [--dataset GSM8K] [--kind unexplained]
    python -m ledger best GSM8K [--metric accuracy]
    python -m ledger evidence llama-2-7b [--dataset GSM8K]
    python -m ledger beats wizardmath llama-2 GSM8K
    python -m ledger origin metamath GSM8K
"""
from __future__ import annotations

import argparse
import json

from . import queries as Q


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
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--store")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("stats")
    c = sub.add_parser("conflicts"); c.add_argument("--dataset"); c.add_argument("--kind"); c.add_argument("--limit", type=int, default=20)
    b = sub.add_parser("best"); b.add_argument("dataset"); b.add_argument("--metric", default="accuracy"); b.add_argument("--limit", type=int, default=10)
    e = sub.add_parser("evidence"); e.add_argument("method"); e.add_argument("--dataset")
    v = sub.add_parser("beats"); v.add_argument("a"); v.add_argument("b"); v.add_argument("dataset")
    o = sub.add_parser("origin"); o.add_argument("method"); o.add_argument("dataset")
    a = ap.parse_args()
    conn = Q.connect(a.store)
    rows = {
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
