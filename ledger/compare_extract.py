"""Compare two extractions of the same papers (Haiku in results_raw.jsonl, a second model in results_raw.<tag>.jsonl).

    python -m ledger.compare_extract --other data/results_raw.opus.jsonl [--json out.json]

Three levels:
1. Cells: a cell is (paper, table, benchmark, value). How many cells of each model the other model also has.
2. Fields: on the cells both have, how often base model, metric and setup fields agree.
3. Graph: the graph rows (after the ingest gate and the name rules) of both, and the conflict check run
   with the second model's rows in place of Haiku's for the papers it read.
"""
from __future__ import annotations

import argparse
import copy
import json
from collections import Counter, defaultdict

from . import normalize as N
from .build_graph import compare, load_rows
from .paths import DATA

FIELDS = ["base_model", "metric", "shots", "cot", "sampling", "tool_use", "is_this_paper", "technique"]


def _read(path) -> dict[str, dict]:
    out = {}
    for line in open(path):
        if line.strip():
            e = json.loads(line)
            out.setdefault(e["arxiv_id"], e)
    return out


def _cell(r: dict) -> tuple:
    return (r["table_n"], N.dataset(r["dataset"]) or r["dataset"].lower(), round(float(r["value"]), 4))


def _norm(field: str, v):
    if field == "base_model":
        return N.model(v) or (v or "").lower() or None
    if field == "metric":
        return (v or "").lower().replace(" ", "")
    if field == "sampling":
        return (v or "").lower() or None
    if field == "technique":
        return (v or "").lower().strip() or None
    return v


def cells(h: dict, o: dict, ids: list[str]) -> dict:
    both = only_h = only_o = 0
    field_same: Counter = Counter()
    field_n: Counter = Counter()
    field_diff: dict[str, list] = defaultdict(list)
    only_h_by_ds: Counter = Counter()
    only_o_by_ds: Counter = Counter()
    for aid in ids:
        hc: dict[tuple, list] = defaultdict(list)
        oc: dict[tuple, list] = defaultdict(list)
        for r in h[aid]["results"]:
            hc[_cell(r)].append(r)
        for r in o[aid]["results"]:
            oc[_cell(r)].append(r)
        for k in set(hc) | set(oc):
            a, b = hc.get(k, []), oc.get(k, [])
            n = min(len(a), len(b))
            both += n
            only_h += len(a) - n
            only_o += len(b) - n
            if len(a) > n:
                only_h_by_ds[k[1]] += len(a) - n
            if len(b) > n:
                only_o_by_ds[k[1]] += len(b) - n
            if len(a) == 1 and len(b) == 1:  # one cell with this value: a clean pair
                for f in FIELDS:
                    va, vb = _norm(f, a[0].get(f)), _norm(f, b[0].get(f))
                    field_n[f] += 1
                    if va == vb:
                        field_same[f] += 1
                    elif len(field_diff[f]) < 400:
                        field_diff[f].append({"paper": aid, "table": k[0], "dataset": k[1], "value": k[2],
                                              "label": a[0]["row_label"], "haiku": a[0].get(f), "other": b[0].get(f)})
    return {"both": both, "only_haiku": only_h, "only_other": only_o,
            "only_haiku_by_dataset": only_h_by_ds.most_common(12), "only_other_by_dataset": only_o_by_ds.most_common(12),
            "field_agree": {f: [field_same[f], field_n[f]] for f in FIELDS}, "field_diff": field_diff}


def graph(h: dict, o: dict, ids: list[str]) -> dict:
    hs = [copy.deepcopy(h[a]) for a in ids]
    os_ = [copy.deepcopy(o[a]) for a in ids]
    _, hr = load_rows(hs)
    _, orr = load_rows(os_)
    key = lambda r: (r["paper"], r["method"], r["dataset"], r["metric"])
    hk: dict = defaultdict(set)
    ok: dict = defaultdict(set)
    for r in hr:
        hk[key(r)].add(r["value"])
    for r in orr:
        ok[key(r)].add(r["value"])
    common = set(hk) & set(ok)
    same = sum(1 for k in common if hk[k] & ok[k])
    diff = [{"key": k, "haiku": sorted(hk[k]), "other": sorted(ok[k])} for k in sorted(common) if not hk[k] & ok[k]]
    return {"rows_haiku": len(hr), "rows_other": len(orr), "keys_haiku": len(hk), "keys_other": len(ok),
            "keys_both": len(common), "keys_both_same_value": same, "keys_both_diff": diff}


def conflicts(h: dict, o: dict, ids: list[str]) -> dict:
    """Run the conflict check on all papers: Haiku rows, then Haiku rows with the other model's rows for `ids`."""
    _, base = load_rows([copy.deepcopy(e) for e in h.values()])
    mixed_src = [copy.deepcopy(o[a] if a in ids else e) for a, e in h.items()]
    _, mixed = load_rows(mixed_src)
    out = {}
    for name, rows in (("haiku", base), ("mixed", mixed)):
        by_id = {r["id"]: r for r in rows}
        _, dis = compare(rows)
        un = [d for d in dis if d["kind"] == "unexplained"]
        out[name] = {"results": len(rows), "disagrees": len(dis), "unexplained": [
            {"method": by_id[d["a"]]["method"], "dataset": by_id[d["a"]]["dataset"], "high": by_id[d["a"]]["value"],
             "high_paper": by_id[d["a"]]["paper"], "low": by_id[d["b"]]["value"], "low_paper": by_id[d["b"]]["paper"]}
            for d in un]}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--other", required=True)
    ap.add_argument("--json")
    a = ap.parse_args()
    h = _read(DATA / "results_raw.jsonl")
    o = _read(a.other)
    ids = [x for x in o if x in h]
    res = {"papers": len(ids), "cells": cells(h, o, ids), "graph": graph(h, o, ids), "conflicts": conflicts(h, o, set(ids))}
    c = res["cells"]
    print(f"papers {len(ids)}; cells both {c['both']}, only Haiku {c['only_haiku']}, only other {c['only_other']}")
    for f, (s, n) in c["field_agree"].items():
        print(f"  {f:14s} agree {s}/{n} = {s / max(n, 1):.1%}")
    g = res["graph"]
    print(f"graph rows Haiku {g['rows_haiku']}, other {g['rows_other']}; keys both {g['keys_both']}, "
          f"same value {g['keys_both_same_value']}, different {len(g['keys_both_diff'])}")
    for k, v in res["conflicts"].items():
        print(f"conflicts [{k}]: results {v['results']}, disagrees {v['disagrees']}, unexplained {len(v['unexplained'])}")
    if a.json:
        open(a.json, "w").write(json.dumps(res, indent=1, default=list))


if __name__ == "__main__":
    main()
