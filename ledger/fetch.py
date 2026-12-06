"""Fetch arXiv papers for one topic and cut out their result tables.

Step 1 of the pipeline. Needs network access to export.arxiv.org and arxiv.org. The arXiv query and the
benchmark names come from the topic (topic.json in the data folder); --query overrides the query.

    python -m ledger.fetch --max 320                              # the topic's own query
    LEDGER_DATA=topics/long-context python -m ledger.fetch --max 60

Writes:
    data/raw/<arxiv_id>.tar        the LaTeX source (not in git)
    data/papers.jsonl              one line per paper: metadata, result tables, arXiv ids it cites
"""
from __future__ import annotations

import argparse
import gzip
import io
import json
import re
import tarfile
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

from . import topic as T
from .paths import DATA

API = "https://export.arxiv.org/api/query"
EPRINT = "https://arxiv.org/e-print/{id}"
ATOM = "{http://www.w3.org/2005/Atom}"
ARXIV_NS = "{http://arxiv.org/schemas/atom}"
UA = "results-ledger/0.1 (research tool)"

# A result table holds numbers such as 56.8 or 0.71. With no benchmark names, a table needs at least 3 of them.
DECIMAL = re.compile(r"(?<![\w.])\d{1,3}\.\d{1,3}(?![\w.])")
TABLE_ENV = re.compile(r"\\begin\{(table\*?|sidewaystable\*?|wraptable)\}(.*?)\\end\{\1\}", re.S)
TABULAR_ENV = re.compile(r"\\begin\{(tabular[x*]?|tabularx|longtable)\}(.*?)\\end\{\1\}", re.S)
CAPTION = re.compile(r"\\caption\{((?:[^{}]|\{[^{}]*\})*)\}", re.S)
LABEL = re.compile(r"\\label\{([^}]*)\}")
ARXIV_ID = re.compile(r"(?:arxiv[:\s/]*|abs/|arXiv\.)(\d{4}\.\d{4,5})", re.I)
MAX_TABLE_CHARS = 7000
MAX_PAPER_CHARS = 24000


def _get(url: str, tries: int = 4) -> bytes:
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except Exception:  # noqa: BLE001 - retry any network fault
            if i == tries - 1:
                raise
            time.sleep(5 * (i + 1))
    raise RuntimeError("unreachable")


def search(query: str, max_results: int, since: str) -> list[dict]:
    """Return arXiv metadata for the query, newest first, at most max_results."""
    out: list[dict] = []
    q = f"({query}) AND submittedDate:[{since}0000 TO 209912312359]"
    start = 0
    while len(out) < max_results:
        n = min(100, max_results - len(out))
        params = urllib.parse.urlencode(
            {"search_query": q, "start": start, "max_results": n,
             "sortBy": "relevance", "sortOrder": "descending"})
        root = ET.fromstring(_get(f"{API}?{params}"))
        entries = root.findall(f"{ATOM}entry")
        if not entries:
            break
        for e in entries:
            aid = e.findtext(f"{ATOM}id", "").rsplit("/abs/", 1)[-1]
            base = re.sub(r"v\d+$", "", aid)
            out.append({
                "arxiv_id": base,
                "version": aid,
                "title": " ".join(e.findtext(f"{ATOM}title", "").split()),
                "abstract": " ".join(e.findtext(f"{ATOM}summary", "").split()),
                "published": e.findtext(f"{ATOM}published", "")[:10],
                "authors": [a.findtext(f"{ATOM}name", "") for a in e.findall(f"{ATOM}author")][:8],
                "primary_category": (e.find(f"{ARXIV_NS}primary_category").get("term")
                                     if e.find(f"{ARXIV_NS}primary_category") is not None else ""),
            })
        start += len(entries)
        time.sleep(3.1)  # arXiv API asks for 3 s between calls
    return out


def _tex_files(blob: bytes) -> dict[str, str]:
    """Return {name: text} for the .tex/.bbl files in an e-print blob (tar.gz, gz, or plain)."""
    files: dict[str, str] = {}
    try:
        with tarfile.open(fileobj=io.BytesIO(blob), mode="r:*") as tf:
            for m in tf.getmembers():
                if m.isfile() and m.name.endswith((".tex", ".bbl", ".bib")) and m.size < 5_000_000:
                    f = tf.extractfile(m)
                    if f:
                        files[m.name] = f.read().decode("utf-8", "replace")
        return files
    except tarfile.TarError:
        pass
    try:
        text = gzip.decompress(blob).decode("utf-8", "replace")
    except OSError:
        text = blob.decode("utf-8", "replace")
    if "\\begin" in text or "\\documentclass" in text:
        files["main.tex"] = text
    return files


def _strip_comments(tex: str) -> str:
    return re.sub(r"(?<!\\)%.*", "", tex)


def tables_from_tex(files: dict[str, str], keywords: re.Pattern | None = None) -> list[dict]:
    """Cut out the tables that mention a benchmark of the topic (any table with numbers when keywords is None)."""
    tables: list[dict] = []
    seen: set[str] = set()
    for name, raw in sorted(files.items()):
        if not name.endswith(".tex"):
            continue
        tex = _strip_comments(raw)
        blocks = [m.group(0) for m in TABLE_ENV.finditer(tex)]
        if not blocks:  # some papers put a bare tabular in a figure or a minipage
            blocks = [m.group(0) for m in TABULAR_ENV.finditer(tex)]
        for b in blocks:
            if keywords is not None and not keywords.search(b):
                continue
            if keywords is None and len(DECIMAL.findall(b)) < 3:
                continue  # no result numbers
            body = re.sub(r"[ \t]+", " ", b).strip()
            key = body[:300]
            if key in seen:
                continue
            seen.add(key)
            cap = CAPTION.search(body)
            lab = LABEL.search(body)
            tables.append({
                "n": len(tables) + 1,
                "file": name,
                "label": lab.group(1) if lab else "",
                "caption": " ".join(cap.group(1).split())[:400] if cap else "",
                "latex": body[:MAX_TABLE_CHARS],
            })
    # keep the paper under the size cap: drop the largest tables last
    total = 0
    kept = []
    for t in tables:
        if total + len(t["latex"]) > MAX_PAPER_CHARS:
            continue
        kept.append(t)
        total += len(t["latex"])
    return kept


def cited_ids(files: dict[str, str], self_id: str) -> list[str]:
    ids = set()
    for text in files.values():
        ids.update(ARXIV_ID.findall(text))
    ids.discard(self_id)
    return sorted(ids)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--query", help="arXiv search query; default: the topic's arxiv_query")
    ap.add_argument("--max", type=int, default=320)
    ap.add_argument("--since", help="first submission day, YYYYMMDD; default: the topic's since")
    ap.add_argument("--out", default=str(DATA / "papers.jsonl"))
    args = ap.parse_args()
    run(args.query, args.max, args.since, Path(args.out))


def run(query: str | None, max_papers: int, since: str | None, out: Path) -> dict:
    topic = T.load(out.parent)
    query = query or topic["arxiv_query"]
    since = since or topic.get("since", "20230101")
    keywords = T.table_keywords(topic)

    raw = out.parent / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    done = {}
    if out.exists():
        for line in out.read_text().splitlines():
            p = json.loads(line)
            done[p["arxiv_id"]] = p

    meta = search(query, max_papers, since)
    print(f"search: {len(meta)} papers for {query!r}")
    n_tables = n_ok = 0
    with out.open("a") as fh:
        for i, m in enumerate(meta, 1):
            if m["arxiv_id"] in done:
                continue
            tar = raw / f"{m['arxiv_id']}.tar"
            try:
                if not tar.exists():
                    tar.write_bytes(_get(EPRINT.format(id=m["version"])))
                    time.sleep(3.1)
                files = _tex_files(tar.read_bytes())
            except Exception as e:  # noqa: BLE001
                print(f"[{i}] {m['arxiv_id']}: source failed: {e}")
                files = {}
            m["tables"] = tables_from_tex(files, keywords)
            m["cites"] = cited_ids(files, m["arxiv_id"])
            m["source"] = "latex" if files else "none"
            fh.write(json.dumps(m) + "\n")
            fh.flush()
            done[m["arxiv_id"]] = m  # the search can return one paper twice
            n_tables += len(m["tables"])
            n_ok += bool(m["tables"])
            print(f"[{i}/{len(meta)}] {m['arxiv_id']} tables={len(m['tables'])} cites={len(m['cites'])}")
    print(f"done: {n_ok} new papers with tables, {n_tables} tables")
    return {"found": len(meta), "with_tables": n_ok, "tables": n_tables}


if __name__ == "__main__":
    main()
