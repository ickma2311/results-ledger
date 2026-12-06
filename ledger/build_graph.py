"""Load papers and extracted results into the persistent Relate store data/ledger.rl.

Step 3 of the pipeline. No network, no API key.

    python -m ledger.build_graph            # rebuilds data/ledger.rl from data/*.jsonl (the GSM8K demo)
    LEDGER_DATA=topics/<slug> python -m ledger.build_graph    # one topic's graph

Graph model
    (:Topic {slug, title, question, area, arxiv_query, profile})   one per store: what the graph covers
    (:Paper {id, title, published, url, proposed_method})
    (:Method {key, name, family})          an evaluated system: a base LLM, or a named method on a base LLM
    (:Dataset {name}) (:Metric {name})
    (:Table {key, paper_id, n, label, caption})
    (:Setup {key, shots, cot, sampling, tool_use, style, setting})   setting: context length, budget, split ...
    (:Result {id, value, label, in_source, scaled, copied_from})

    (Paper)-[:PROPOSES]->(Method)          (Method)-[:BASED_ON]->(Method)
    (Paper)-[:REPORTS]->(Result)           (Paper)-[:CITES]->(Paper)
    (Result)-[:OF_METHOD]->(Method)        (Result)-[:ON_DATASET]->(Dataset)
    (Result)-[:MEASURED_BY]->(Metric)      (Result)-[:UNDER]->(Setup)
    (Result)-[:FROM_TABLE]->(Table)        (Table)-[:IN_PAPER]->(Paper)
    (Result)-[:AGREES_WITH]->(Result)      same method, dataset and metric, same number, other paper
    (Result)-[:DISAGREES_WITH {gap, explained_by, kind}]->(Result)   the conflict check
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from itertools import combinations

import relate

from . import normalize as N
from . import topic as T
from .paths import DATA, STORE

SUBSET = re.compile(r"subset|slice|sampled|\bn\s*=|[\-_]v\d\b", re.I)
GAP_ABS = 1.0   # points on the percent scale
GAP_REL = 0.03  # 3 percent of the larger number


def load_rows(extracted: list[dict] | None = None) -> tuple[list[dict], list[dict]]:
    """Graph rows from the extracted tables; `extracted` replaces data/results_raw.jsonl (for model checks)."""
    N.configure(T.load(DATA))
    papers = {json.loads(l)["arxiv_id"]: json.loads(l) for l in (DATA / "papers.jsonl").read_text().splitlines() if l.strip()}
    if extracted is None:
        extracted = [json.loads(l) for l in (DATA / "results_raw.jsonl").read_text().splitlines() if l.strip()]
    results: list[dict] = []
    seen_papers = set()
    for e in extracted:
        aid = e["arxiv_id"]
        if aid in seen_papers or aid not in papers:
            continue
        seen_papers.add(aid)
        rows = [r for r in e["results"] if r.get("in_source")]  # the ingest number gate
        N.scale_values(rows)
        tables = {t["n"]: t for t in papers[aid]["tables"]}
        for i, r in enumerate(rows):
            ds = N.dataset(r["dataset"])
            met = N.metric(r["metric"], " ".join(x for x in (r.get("sampling"), r.get("technique"), r.get("row_label")) if x))
            if not ds or not met or r["table_n"] not in tables:
                continue  # outside the area, or a number that is not a score (a drop, tokens, a rate of errors)
            if SUBSET.search(f'{r["dataset"]} {r.get("row_label") or ""}'):
                continue  # a slice of the benchmark ('GSM8K-v1', 'N=100', 'subset'), not the full test set
            if not 0 <= r["value_pct"] <= 100:
                continue  # a score is on the percent scale; anything else is a delta or a count
            key, base, name = N.system(r, e.get("proposed_method"))
            if N.is_benchmark_name(r.get("row_label") or "") or key in ("unknown", "random", "ours"):
                continue  # a transposed table: the row label is a benchmark, so the method is not known
            setup_key, setup = N.setup(r)
            results.append({
                "id": f"{aid}#t{r['table_n']}#{i}",
                "paper": aid,
                "table_key": f"{aid}#t{r['table_n']}",
                "method": key, "method_name": name, "base": base,
                "is_this_paper": bool(r.get("is_this_paper")),
                "dataset": ds,
                "metric": met,
                "value": float(r["value_pct"]),
                "raw_value": float(r["value"]),
                "label": r.get("row_label") or "",
                "scaled": r.get("scaled", False),
                "copied_from": r.get("source_note"),
                "setup_key": setup_key, **{f"setup_{k}": v for k, v in setup.items()},
            })
        papers[aid]["proposed_method_name"] = e.get("proposed_method")
    return [p for a, p in papers.items() if a in seen_papers], pick_main(results)


MEAN = re.compile(r"\bmean\b|\bavg\b|\baverage\b|\boverall\b", re.I)
# Row labels of one run among several: a seed, a k, a length, a budget, a step.
VARIANT_RUN = re.compile(r"\bseed\b|\bk\s*=|\blen(gth)?\b|\bbudget\b|\bstep\b|\bepoch\b|\brun\s*\d", re.I)


def pick_main(results: list[dict]) -> list[dict]:
    """One number per (paper, method, dataset, metric, setup).

    Use the first table that has the key (main table first). Inside that table, when there are several numbers
    (seeds, k values, lengths), take the mean row; else the one row with no run marker in its label. When the rule
    cannot choose between runs of one row, keep the first number, mark it `ambiguous`, and leave it out of the
    conflict check."""
    groups: dict[tuple, list[dict]] = {}
    for r in results:
        groups.setdefault((r["paper"], r["method"], r["dataset"], r["metric"], r["setup_key"]), []).append(r)
    out = []
    for rs in groups.values():
        same_table = [r for r in rs if r["table_key"] == rs[0]["table_key"]]
        if len({r["value"] for r in same_table}) == 1:
            out.append({**same_table[0], "ambiguous": False})
            continue
        means = [r for r in same_table if MEAN.search(r["label"])]
        plain = [r for r in same_table if not VARIANT_RUN.search(r["label"])]
        for cand in (means, plain):
            if cand and len({r["value"] for r in cand}) == 1:
                out.append({**cand[0], "ambiguous": False})
                break
        else:
            # Runs of one row (same label, or all labels carry a run marker): no main number. Otherwise the
            # rows are different rows of the table, and the first one stays (main row first), as before.
            runs = len({r["label"] for r in same_table}) == 1 or not plain
            out.append({**same_table[0], "ambiguous": runs})
    return out


SETUP_FIELDS = ["shots", "cot", "sampling", "tool_use", "style", "setting"]


def explain(a: dict, b: dict) -> list[str]:
    """Setup fields that differ between two results (unknown on one side counts as a possible cause)."""
    out = []
    for f in SETUP_FIELDS:
        va, vb = a[f"setup_{f}"], b[f"setup_{f}"]
        if va != vb:
            out.append(f"{f}: {va if va is not None else '?'} vs {vb if vb is not None else '?'}")
    if a["scaled"] != b["scaled"]:
        out.append("scale: fraction vs percent")
    return out


def compare(results: list[dict]) -> tuple[list[dict], list[dict]]:
    groups: dict[tuple, list[dict]] = {}
    for r in results:
        if r.get("ambiguous"):
            continue  # the paper has several numbers for this key and the rule cannot pick one
        groups.setdefault((r["method"], r["dataset"], r["metric"]), []).append(r)
    agree, disagree = [], []
    for rs in groups.values():
        for a, b in combinations(rs, 2):
            if a["paper"] == b["paper"]:
                continue
            if a["setup_setting"] and b["setup_setting"] and a["setup_setting"] != b["setup_setting"]:
                continue  # two stated test conditions (8k vs 128k context): two different measurements, not a conflict
            gap = round(abs(a["value"] - b["value"]), 4)
            hi, lo = (a, b) if a["value"] >= b["value"] else (b, a)
            if gap < 1e-9:
                agree.append({"a": a["id"], "b": b["id"]})
            elif gap >= GAP_ABS and gap >= GAP_REL * hi["value"]:
                why = explain(hi, lo)
                known = [w for w in why if "?" not in w]
                if N.profile() == "math":
                    stated = hi["setup_shots"] is not None and lo["setup_shots"] is not None
                else:  # any setup field that both tables state (and that is the same, as `why` is empty)
                    stated = any(hi[f"setup_{f}"] is not None and lo[f"setup_{f}"] is not None for f in SETUP_FIELDS)
                if known:
                    kind = "explained"
                elif why or not stated:
                    kind = "unclear"  # a setup field is unknown, or a table does not state the shots
                    why = why or ["setup not stated in either table"]
                else:
                    kind = "unexplained"  # same stated setup, different number
                origin = next((x for x in (a, b) if x["is_this_paper"]), None)
                disagree.append({"a": hi["id"], "b": lo["id"], "gap": gap, "explained_by": "; ".join(why) or "none found",
                                 "kind": kind, "vs_origin": bool(origin)})
    return agree, disagree


def chunks(xs: list, n: int = 400):
    for i in range(0, len(xs), n):
        yield xs[i:i + n]


def build(store) -> dict:
    papers, results = load_rows()
    agree, disagree = compare(results)
    tmp = store.with_suffix(".tmp.rl")
    if tmp.exists():
        tmp.unlink() if tmp.is_file() else shutil.rmtree(tmp)
    conn = relate.connect(str(tmp))
    for stmt in [
        "CREATE CONSTRAINT FOR (p:Paper) REQUIRE p.id IS UNIQUE",
        "CREATE CONSTRAINT FOR (m:Method) REQUIRE m.key IS UNIQUE",
        "CREATE CONSTRAINT FOR (r:Result) REQUIRE r.id IS UNIQUE",
        "CREATE INDEX FOR (d:Dataset) ON (d.name)",
        "CREATE INDEX FOR (m:Metric) ON (m.name)",
        "CREATE INDEX FOR (t:Table) ON (t.key)",
        "CREATE INDEX FOR (s:Setup) ON (s.key)",
    ]:
        conn.execute(stmt)
    t = T.load(DATA)
    conn.execute("CREATE (:Topic {slug: $slug, title: $title, question: $question, area: $area, "
                 "arxiv_query: $q, profile: $profile, benchmarks: $bench})",
                 {"slug": t["slug"], "title": t.get("title", ""), "question": t.get("question", ""), "area": t["area"],
                  "q": t["arxiv_query"], "profile": t["profile"],
                  "bench": ", ".join(b["name"] for b in t.get("benchmarks", []))})
    ids = {p["arxiv_id"] for p in papers}
    for ch in chunks([{"id": p["arxiv_id"], "title": p["title"], "published": p["published"],
                       "url": f"https://arxiv.org/abs/{p['arxiv_id']}",
                       "proposed_method": p.get("proposed_method_name")} for p in papers]):
        conn.execute("UNWIND $rows AS r CREATE (:Paper {id: r.id, title: r.title, published: r.published, "
                     "url: r.url, proposed_method: r.proposed_method})", {"rows": ch})
    cites = [{"a": p["arxiv_id"], "b": c} for p in papers for c in p.get("cites", []) if c in ids]
    for ch in chunks(cites):
        conn.execute("UNWIND $rows AS r MATCH (a:Paper {id: r.a}), (b:Paper {id: r.b}) CREATE (a)-[:CITES]->(b)", {"rows": ch})
    tables = {}
    for p in papers:
        for t in p["tables"]:
            tables[f"{p['arxiv_id']}#t{t['n']}"] = {"key": f"{p['arxiv_id']}#t{t['n']}", "paper": p["arxiv_id"], "n": t["n"],
                                                    "label": t["label"], "caption": t["caption"]}
    used_tables = {r["table_key"] for r in results}
    for ch in chunks([t for k, t in tables.items() if k in used_tables]):
        conn.execute("UNWIND $rows AS r MATCH (p:Paper {id: r.paper}) CREATE (t:Table {key: r.key, paper_id: r.paper, n: r.n, "
                     "label: r.label, caption: r.caption})-[:IN_PAPER]->(p)", {"rows": ch})
    methods = {}
    for r in results:
        methods.setdefault(r["method"], {"key": r["method"], "name": r["method_name"], "base": r["base"]})
        if r["base"] and r["base"] != r["method"]:
            methods.setdefault(r["base"], {"key": r["base"], "name": r["base"], "base": None})
    conn.execute("UNWIND $rows AS r CREATE (:Method {key: r.key, name: r.name})", {"rows": list(methods.values())})
    conn.execute("UNWIND $rows AS r MATCH (m:Method {key: r.key}), (b:Method {key: r.base}) CREATE (m)-[:BASED_ON]->(b)",
                 {"rows": [m for m in methods.values() if m["base"] and m["base"] != m["key"]]})
    conn.execute("UNWIND $rows AS n CREATE (:Dataset {name: n})", {"rows": sorted({r["dataset"] for r in results})})
    conn.execute("UNWIND $rows AS n CREATE (:Metric {name: n})", {"rows": sorted({r["metric"] for r in results})})
    setups = {r["setup_key"]: {"key": r["setup_key"], **{f: r[f"setup_{f}"] for f in SETUP_FIELDS}} for r in results}
    conn.execute("UNWIND $rows AS r CREATE (:Setup {key: r.key, shots: r.shots, cot: r.cot, sampling: r.sampling, "
                 "tool_use: r.tool_use, style: r.style, setting: r.setting})", {"rows": list(setups.values())})
    for ch in chunks(results, 300):
        conn.execute(
            "UNWIND $rows AS r "
            "MATCH (p:Paper {id: r.paper}), (m:Method {key: r.method}), (d:Dataset {name: r.dataset}), "
            "(x:Metric {name: r.metric}), (s:Setup {key: r.setup_key}), (t:Table {key: r.table_key}) "
            "CREATE (res:Result {id: r.id, value: r.value, raw_value: r.raw_value, label: r.label, scaled: r.scaled, "
            "copied_from: r.copied_from, ambiguous: r.ambiguous, in_source: true}) "
            "CREATE (p)-[:REPORTS]->(res), (res)-[:OF_METHOD]->(m), (res)-[:ON_DATASET]->(d), "
            "(res)-[:MEASURED_BY]->(x), (res)-[:UNDER]->(s), (res)-[:FROM_TABLE]->(t)", {"rows": ch})
    prop = [{"p": r["paper"], "m": r["method"]} for r in results if r["is_this_paper"]]
    prop = [dict(t) for t in {tuple(sorted(d.items())) for d in prop}]
    conn.execute("UNWIND $rows AS r MATCH (p:Paper {id: r.p}), (m:Method {key: r.m}) CREATE (p)-[:PROPOSES]->(m)", {"rows": prop})
    for ch in chunks(agree):
        conn.execute("UNWIND $rows AS r MATCH (a:Result {id: r.a}), (b:Result {id: r.b}) CREATE (a)-[:AGREES_WITH]->(b)", {"rows": ch})
    for ch in chunks(disagree):
        conn.execute("UNWIND $rows AS r MATCH (a:Result {id: r.a}), (b:Result {id: r.b}) "
                     "CREATE (a)-[:DISAGREES_WITH {gap: r.gap, explained_by: r.explained_by, kind: r.kind, "
                     "vs_origin: r.vs_origin}]->(b)", {"rows": ch})
    counts = {
        "papers": len(papers), "results": len(results), "methods": len(methods), "tables": len(used_tables),
        "setups": len(setups), "cites": len(cites), "agrees": len(agree), "disagrees": len(disagree),
        "unexplained": sum(d["kind"] == "unexplained" for d in disagree),
        "ambiguous": sum(r["ambiguous"] for r in results),
    }
    check = conn.execute("MATCH (r:Result) RETURN count(r) AS n").single()["n"]
    conn.close()
    if check != len(results):
        raise SystemExit(f"read-back failed: {check} Result nodes, expected {len(results)}")
    if store.exists():
        store.unlink() if store.is_file() else shutil.rmtree(store)
    tmp.rename(store)
    return counts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", default=str(STORE))
    a = ap.parse_args()
    from pathlib import Path
    counts = build(Path(a.store))
    (DATA / "graph_stats.json").write_text(json.dumps(counts, indent=1))
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
