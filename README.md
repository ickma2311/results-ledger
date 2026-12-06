# Results Ledger

**A graph of the benchmark numbers that papers report, with a check for numbers that do not agree.**

Papers copy each other's results tables. The same model on the same benchmark often shows up with
different numbers in different papers: 8-shot in one, 0-shot in another, a shorter context, a typo, or a number
copied from a preprint that changed later. Results Ledger takes **any topic or question** ("long-context
benchmarks", "code generation on HumanEval"), finds the arXiv papers, reads their LaTeX result tables, stores
every reported number as a node in a [Relate](https://github.com/relatedb/relate) graph, and links two numbers
with `DISAGREES_WITH` when they should be the same and are not. Each conflict says which setup fields differ
(shots, chain of thought, sampling, tool use, and a free `setting` such as context length or memory budget), so
you can see if the gap has a reason or not.

```bash
python -m ledger build "long-context benchmarks for language models" --slug long-context --max 60
python -m ledger --topic long-context conflicts
python -m ledger ask --topic long-context "Which LongBench numbers for Llama-3.1-8B disagree, and why?"
```

Two graphs are in the repo:

| Graph | Folder | Papers | Results | Conflicts | Note |
|---|---|---|---|---|---|
| Math reasoning (GSM8K demo) | `data/` | 286 | 4,473 | 2,280 (8 unexplained) | the main demo; the default graph |
| Long-context benchmarks | `topics/long-context/` | 57 | 3,551 | 14 | made with one `ledger build` command, 0.18 USD |

Built for the Relate by Neo4j hackathon (2026).

## Relate mode and data location

- **Mode:** embedded, single file. `relate.connect("data/ledger.rl")` (`pip install relate-db`, 1.5.0). No server and no account.
- **Persistent store:** `data/ledger.rl`. `python -m ledger.build_graph` writes it from the JSONL files, reads the
  count back, and swaps it in only when the count matches.
- **One store per topic:** the GSM8K demo is `data/ledger.rl`; a topic made with `ledger build` is
  `topics/<slug>/ledger.rl`, next to its own `topic.json`, `papers.jsonl` and `results_raw.jsonl`.
  `--topic <slug>` picks it in the command line, the agent and the web page.
- **Inputs:** `data/papers.jsonl` (arXiv metadata, the cut-out result tables, cited arXiv ids) and
  `data/results_raw.jsonl` (rows extracted from those tables). The LaTeX downloads stay in `data/raw/` and
  are not in git.

## Graph model

```
(:Topic {slug, title, question, area, arxiv_query, profile, benchmarks})   what the store covers
(:Paper {id, title, published, url, proposed_method})
(:Method {key, name})        a base model ("llama-2-7b") or a named method on a base model
(:Dataset {name})  (:Metric {name})  (:Setup {key, shots, cot, sampling, tool_use, style, setting})
(:Table {key, paper_id, n, label, caption})
(:Result {id, value, raw_value, label, scaled, copied_from})

(Paper)-[:REPORTS]->(Result)          (Paper)-[:CITES]->(Paper)
(Paper)-[:PROPOSES]->(Method)         (Method)-[:BASED_ON]->(Method)
(Result)-[:OF_METHOD]->(Method)       (Result)-[:ON_DATASET]->(Dataset)
(Result)-[:MEASURED_BY]->(Metric)     (Result)-[:UNDER]->(Setup)
(Result)-[:FROM_TABLE]->(Table)       (Table)-[:IN_PAPER]->(Paper)
(Result)-[:AGREES_WITH]->(Result)                                 same number, other paper
(Result)-[:DISAGREES_WITH {gap, kind, explained_by}]->(Result)    the conflict check
```

A conflict needs a gap of at least 1 point and at least 3 % of the larger number. `kind` is `explained`
(a known setup field differs), `unclear` (a setup field is unknown on one side) or `unexplained` (same
known setup, different number). Two results with two different stated `setting` values (8k vs 128k context)
are two measurements, not a conflict, and are not compared.

## Why a graph

The questions are about connections, not rows:

- *Which numbers for Llama-2-7B on GSM8K disagree, and does the low paper cite the high one?*
  `(Paper)-[:REPORTS]->(Result)-[:DISAGREES_WITH]->(Result)<-[:REPORTS]-(Paper)-[:CITES]->(Paper)`
- *Does method A beat method B under the same setup?* Both results must hang off the same `(:Table)`.
- *What does the paper that proposes a method say, and what do the papers that cite it say?*
  `(Paper)-[:PROPOSES]->(Method)<-[:OF_METHOD]-(Result)`

## Quick start (use the graph in the repo)

`data/ledger.rl` is in git, so you can browse and ask without new extraction. Steps 2 and 3 need no key.

```bash
# 1. get the code and install it (Python 3.10 or later)
git clone https://github.com/ickma2311/results-ledger.git
cd results-ledger
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. web page: open http://localhost:8000, stop with Ctrl+C
python -m ledger.web.server

# 3. command line
python -m ledger stats
python -m ledger conflicts --kind unexplained
python -m ledger best GSM8K
python -m ledger evidence llama-2-7b --dataset GSM8K

# 4. ask in plain words (needs an Anthropic API key; Claude Sonnet 5.5)
export Claude_API_KEY=...            # or ANTHROPIC_API_KEY
python -m ledger.agent "Which GSM8K numbers for Llama-2-7B disagree, and why?"
```

One process at a time opens `data/ledger.rl`: stop the web page before you run steps 3 or 4.

## Build a graph for any topic

`python -m ledger build "<topic or question>"` runs the whole pipeline into `topics/<slug>/`. It needs an
Anthropic API key and network access to arXiv. The GSM8K demo in `data/` is not touched.

```bash
export Claude_API_KEY=...            # or ANTHROPIC_API_KEY
python -m ledger build "long-context benchmarks for language models" --slug long-context --max 60
```

| Step | What it does | Output |
|---|---|---|
| 0. plan | Claude Haiku 5.5 turns the question into an arXiv query, a benchmark list with aliases, and a one-line area. Skipped when you give `--query` and `--benchmarks`. | `topic.json` |
| 1. fetch | arXiv search, LaTeX source, the tables that name a benchmark of the plan | `papers.jsonl` |
| 2. extract | Claude Haiku 5.5 reads the tables (Message Batches). Stops when the estimate is above `--max-usd` (default 1.00). | `results_raw.jsonl` |
| 3. graph | the same graph model and conflict check as the demo | `ledger.rl`, `graph_stats.json` |

Each step prints its count and the command stops at a step that gives 0. To change the plan, edit
`topics/<slug>/topic.json` (or use `--plan-only` first, then edit) and run the same command again: finished
steps are kept. `--replan` makes a new plan. Cost: about 0.003 USD per paper with Haiku 5.5 batches; the
long-context graph (57 papers) cost 0.18 USD (plan 0.001, extraction 0.17). `ledger build` lets Haiku write up to
32000 tokens per paper (`LEDGER_MAX_TOKENS`): with 16000, 15 of 57 long-context papers were cut off.

Then:

```bash
python -m ledger topics                                   # list the graphs
python -m ledger --topic long-context stats
python -m ledger --topic long-context conflicts
python -m ledger --topic long-context best RULER          # the benchmark's most used metric
python -m ledger.web.server --topic long-context          # http://localhost:8000
python -m ledger ask --topic long-context "Which RULER numbers disagree, and why?"
```

### Name rules: general, with an optional math profile

The rules in `ledger/normalize.py` are plain code. `topic.json` picks a profile:

- `general` (every new topic): a benchmark counts when its name matches a name or alias of the plan (case and
  punctuation do not count). A name with an extra part keeps it: `RULER (128k)` becomes `RULER 128k`, not
  `RULER`. `accept_other_benchmarks: true` also keeps other benchmarks of the area under their own names.
  Metrics keep their own names (`f1`, `exact-match`, `ndcg@10`, `rouge-l`), with a few synonyms (`Acc.` is
  `accuracy`; `Avg.`, `mean` and `overall` are `score`). Model families (Llama, Qwen, GPT and others) work for
  any topic.
- `math` (the GSM8K demo, `data/topic.json`): the math benchmark list, named math models (WizardMath,
  MetaMath ...), and all top-1 scores (accuracy, exact match, pass@1) as one measure.

## Run the demo pipeline step by step (GSM8K)

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt

# 1. papers: arXiv search + LaTeX source + result tables (about 90 minutes for 320 papers, 3 s between calls)
python -m ledger.fetch --max 320       # the query comes from data/topic.json (abs:GSM8K)

# 2. results: Claude Haiku 5.5 reads each table (Message Batches, strict JSON schema)
export Claude_API_KEY=...            # or ANTHROPIC_API_KEY
python -m ledger.extract estimate    # cost before you spend; hard cap 9.50 USD in ledger/spend.py
python -m ledger.extract submit && python -m ledger.extract collect

# 3. graph
python -m ledger.build_graph

# 4. ask
python -m ledger stats
python -m ledger conflicts --dataset GSM8K --kind unexplained
python -m ledger best GSM8K
python -m ledger evidence llama-2-7b --dataset GSM8K
python -m ledger beats metamath llama-2 GSM8K
python -m ledger origin metamath GSM8K
python -m ledger.web.server           # http://localhost:8000

# 5. ask in plain words (Claude Sonnet 5.5 calls the queries above as tools)
python -m ledger.agent "Which GSM8K numbers for Llama-2-7B disagree, and why?"
```

Steps 3 and 4 need no network and no key. One process at a time opens `data/ledger.rl`: stop the web server
before you run the command line on the same store.

## Check the extraction with a second model

`LEDGER_EXTRACT_MODEL` makes `ledger.extract` use another model and write its own files, so the Haiku rows stay
as they are:

```bash
LEDGER_EXTRACT_MODEL=claude-opus-5-5 python -m ledger.extract submit --ids data/opus_sample_ids.txt
LEDGER_EXTRACT_MODEL=claude-opus-5-5 python -m ledger.extract collect      # -> data/results_raw.opus.jsonl
python -m ledger.compare_extract --other data/results_raw.opus.jsonl        # cells, fields, graph keys, conflicts
```

On 40 papers (2026-12-06), every Haiku number was in its table, and 97 % of the graph keys that both models have
got the same value from Opus 5.5.

## Trust rules

- **Number gate at ingest:** each extracted number must appear in the LaTeX of its own table. Rows that fail
  are kept in `results_raw.jsonl` with `in_source: false` and do not enter the graph.
- **Plain-code names:** model, benchmark, metric and setup keys come from rules in `ledger/normalize.py`, not
  from the model, so you can read why two rows count as the same thing.
- **Number gate at answer:** every number in an agent answer must appear in a tool result of that run;
  the agent lists any number that does not.
- **Spend log:** every Claude call, for every topic, goes to `data/spend.jsonl` with its token counts and cost.
  One cap (`LEDGER_CAP_USD`, default 9.50 USD) covers all topics.

## Tests

```bash
python -m unittest tests/test_fixture.py   # 2-paper math fixture, builds a store and asks it
python -m unittest tests/test_general.py   # general profile: name rules and a 2-paper long-context graph
```

## License

MIT. See `LICENSE`.
