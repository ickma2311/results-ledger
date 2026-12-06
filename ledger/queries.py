"""Read-only questions to the Relate store. No network, no API key.

Each function returns a list of plain dicts, so the CLI, the web page and the agent share one code path.
"""
from __future__ import annotations

import relate

from .paths import STORE


def connect(store=None):
    return relate.connect(str(store or STORE))


def _rows(conn, q: str, **params) -> list[dict]:
    return [dict(r) for r in conn.execute(q, params)]


def stats(conn) -> list[dict]:
    out = []
    for label in ["Paper", "Result", "Method", "Dataset", "Metric", "Table", "Setup"]:
        out.append({"what": label, "n": conn.execute(f"MATCH (x:{label}) RETURN count(x) AS n").single()["n"]})
    for rel in ["REPORTS", "CITES", "AGREES_WITH", "DISAGREES_WITH", "PROPOSES", "BASED_ON"]:
        out.append({"what": rel, "n": conn.execute(f"MATCH ()-[e:{rel}]->() RETURN count(e) AS n").single()["n"]})
    return out


def conflicts(conn, dataset: str | None = None, kind: str | None = None, limit: int = 20) -> list[dict]:
    """Pairs of papers that report different numbers for the same method, benchmark and metric."""
    return _rows(conn, """
        MATCH (pa:Paper)-[:REPORTS]->(a:Result)-[d:DISAGREES_WITH]->(b:Result)<-[:REPORTS]-(pb:Paper)
        MATCH (a)-[:OF_METHOD]->(m:Method), (a)-[:ON_DATASET]->(ds:Dataset), (a)-[:MEASURED_BY]->(x:Metric)
        WHERE ($dataset IS NULL OR ds.name = $dataset) AND ($kind IS NULL OR d.kind = $kind)
        RETURN m.name AS method, m.key AS method_key, ds.name AS dataset, x.name AS metric,
               a.value AS high, pa.id AS high_paper, b.value AS low, pb.id AS low_paper,
               d.gap AS gap, d.kind AS kind, d.explained_by AS explained_by
        ORDER BY d.gap DESC LIMIT $limit""", dataset=dataset, kind=kind, limit=limit)


def topic(conn) -> dict:
    """What the store covers: the Topic node (an old store with no Topic node is the GSM8K demo)."""
    rows = _rows(conn, "MATCH (t:Topic) RETURN t.slug AS slug, t.title AS title, t.question AS question, "
                       "t.area AS area, t.arxiv_query AS arxiv_query, t.profile AS profile, t.benchmarks AS benchmarks")
    if rows:
        return rows[0]
    from .topic import GSM8K_DEMO
    return {k: GSM8K_DEMO[k] for k in ("slug", "title", "question", "area", "arxiv_query", "profile")}


def main_metric(conn, dataset: str) -> str | None:
    """The metric with the most results on a benchmark."""
    rows = _rows(conn, """
        MATCH (r:Result)-[:ON_DATASET]->(:Dataset {name: $dataset}), (r)-[:MEASURED_BY]->(x:Metric)
        RETURN x.name AS metric, count(r) AS n ORDER BY n DESC LIMIT 1""", dataset=dataset)
    return rows[0]["metric"] if rows else None


def best(conn, dataset: str, metric: str | None = None, limit: int = 10) -> list[dict]:
    """Highest reported numbers on one benchmark, with the paper that reports each.
    With no metric, the benchmark's most used metric."""
    metric = metric or main_metric(conn, dataset)
    return _rows(conn, """
        MATCH (p:Paper)-[:REPORTS]->(r:Result)-[:ON_DATASET]->(:Dataset {name: $dataset})
        MATCH (r)-[:MEASURED_BY]->(:Metric {name: $metric}), (r)-[:OF_METHOD]->(m:Method)
        RETURN m.name AS method, $metric AS metric, r.value AS value, p.id AS paper, p.title AS title
        ORDER BY r.value DESC LIMIT $limit""", dataset=dataset, metric=metric, limit=limit)


def evidence(conn, method: str, dataset: str | None = None) -> list[dict]:
    """Every reported number for a method (key or name part), with paper, table and setup."""
    return _rows(conn, """
        MATCH (p:Paper)-[:REPORTS]->(r:Result)-[:OF_METHOD]->(m:Method)
        WHERE toLower(m.key) CONTAINS toLower($method) OR toLower(m.name) CONTAINS toLower($method)
        MATCH (r)-[:ON_DATASET]->(ds:Dataset), (r)-[:MEASURED_BY]->(x:Metric), (r)-[:UNDER]->(s:Setup),
              (r)-[:FROM_TABLE]->(t:Table)
        WHERE $dataset IS NULL OR ds.name = $dataset
        RETURN m.name AS method, ds.name AS dataset, x.name AS metric, r.value AS value, p.id AS paper,
               t.n AS table_n, s.shots AS shots, s.cot AS cot, s.sampling AS sampling, s.tool_use AS tool_use
        ORDER BY ds.name, x.name, r.value DESC""", method=method, dataset=dataset)


def beats(conn, a: str, b: str, dataset: str) -> list[dict]:
    """Papers that report both methods on the benchmark in the same table: a head-to-head with one setup."""
    return _rows(conn, """
        MATCH (t:Table)<-[:FROM_TABLE]-(ra:Result)-[:OF_METHOD]->(ma:Method),
              (t)<-[:FROM_TABLE]-(rb:Result)-[:OF_METHOD]->(mb:Method),
              (ra)-[:ON_DATASET]->(d:Dataset {name: $dataset}), (rb)-[:ON_DATASET]->(d),
              (ra)-[:MEASURED_BY]->(x:Metric), (rb)-[:MEASURED_BY]->(x)
        WHERE toLower(ma.key) CONTAINS toLower($a) AND toLower(mb.key) CONTAINS toLower($b) AND ma <> mb
        RETURN t.paper_id AS paper, t.n AS table_n, x.name AS metric, ma.name AS method_a, ra.value AS a,
               mb.name AS method_b, rb.value AS b, round((ra.value - rb.value) * 100) / 100.0 AS diff
        ORDER BY paper""", a=a, b=b, dataset=dataset)


def origin(conn, method: str, dataset: str) -> list[dict]:
    """The paper that proposes the method, its own number, and the numbers other papers give for it."""
    return _rows(conn, """
        MATCH (src:Paper)-[:PROPOSES]->(m:Method)
        WHERE toLower(m.key) CONTAINS toLower($method)
        MATCH (src)-[:REPORTS]->(own:Result)-[:OF_METHOD]->(m), (own)-[:ON_DATASET]->(:Dataset {name: $dataset})
        OPTIONAL MATCH (other:Paper)-[:REPORTS]->(r:Result)-[:OF_METHOD]->(m)
        WHERE other <> src AND (r)-[:ON_DATASET]->(:Dataset {name: $dataset})
        RETURN m.name AS method, src.id AS origin_paper, own.value AS origin_value,
               other.id AS other_paper, r.value AS other_value,
               EXISTS { (other)-[:CITES]->(src) } AS cites_origin""", method=method, dataset=dataset)


def datasets(conn) -> list[dict]:
    return _rows(conn, """
        MATCH (r:Result)-[:ON_DATASET]->(d:Dataset)
        RETURN d.name AS dataset, count(r) AS results ORDER BY results DESC""")


def neighborhood(conn, method: str, dataset: str) -> dict:
    """Nodes and edges around one (method, benchmark): papers, results, setups, and the agree/disagree links."""
    rows = _rows(conn, """
        MATCH (p:Paper)-[:REPORTS]->(r:Result)-[:OF_METHOD]->(m:Method {key: $method}),
              (r)-[:ON_DATASET]->(:Dataset {name: $dataset}), (r)-[:UNDER]->(s:Setup), (r)-[:MEASURED_BY]->(x:Metric)
        RETURN p.id AS paper, p.title AS title, r.id AS result, r.value AS value, x.name AS metric,
               s.key AS setup, m.name AS method""", method=method, dataset=dataset)
    ids = [r["result"] for r in rows]
    links = _rows(conn, """
        MATCH (a:Result)-[e:DISAGREES_WITH|AGREES_WITH]->(b:Result)
        WHERE a.id IN $ids AND b.id IN $ids
        RETURN a.id AS source, b.id AS target, type(e) AS type, e.gap AS gap, e.explained_by AS why""", ids=ids)
    cites = _rows(conn, """
        MATCH (a:Paper)-[:CITES]->(b:Paper) WHERE a.id IN $ps AND b.id IN $ps
        RETURN a.id AS source, b.id AS target""", ps=sorted({r["paper"] for r in rows}))
    nodes, edges = {}, []
    for r in rows:
        nodes[r["paper"]] = {"id": r["paper"], "kind": "paper", "label": r["paper"], "title": r["title"]}
        nodes[r["result"]] = {"id": r["result"], "kind": "result", "label": f"{r['value']:g} ({r['metric']})",
                              "setup": r["setup"]}
        edges.append({"source": r["paper"], "target": r["result"], "type": "REPORTS"})
    for l in links:
        edges.append(l)
    for c in cites:
        edges.append({**c, "type": "CITES"})
    return {"method": rows[0]["method"] if rows else method, "dataset": dataset,
            "nodes": list(nodes.values()), "edges": edges}
