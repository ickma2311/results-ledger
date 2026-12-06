"""Rule-based names: one key for each model, benchmark, metric and setup.

No LLM here: the rules are plain code, so a judge can read why two rows count as the same thing.

Two profiles (set by `configure(topic)`; topic.json in the data folder):
    general   any benchmark. A benchmark matches the topic's names and aliases (punctuation and case do not count);
              metrics keep their own names (F1 stays F1, nDCG@10 stays nDCG@10), with a few plain synonyms.
    math      the GSM8K demo: the rules below that name math benchmarks and math models, and all top-1 scores
              (accuracy, exact match, solve rate, pass@1) count as one measure.
"""
from __future__ import annotations

import re

_PROFILE = "math"
_ALIASES: dict[str, str] = {}   # squashed name -> canonical benchmark (general profile)
_ACCEPT_OTHER = False


def _squash(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (s or "").lower())


def configure(topic: dict) -> None:
    """Use the rules of this topic. The default (no call) is the math profile of the GSM8K demo."""
    global _PROFILE, _ALIASES, _ACCEPT_OTHER
    _PROFILE = topic.get("profile", "general")
    _ACCEPT_OTHER = bool(topic.get("accept_other_benchmarks"))
    _ALIASES = {}
    for b in topic.get("benchmarks", []):
        for n in [b["name"], *b.get("aliases", [])]:
            if n.isascii() and _squash(n):  # '∞Bench' would squash to 'bench' and match too much
                _ALIASES.setdefault(_squash(n), b["name"])


def profile() -> str:
    return _PROFILE

# ---- benchmarks -------------------------------------------------------------------------------
DATASETS = [
    (r"gsm[\s\-_]?hard", "GSM-Hard"),
    (r"gsm[\s\-_]?plus", "GSM-Plus"),
    (r"gsm[\s\-_]?8k|gsm", "GSM8K"),
    (r"math[\s\-_]?500", "MATH-500"),
    (r"math|competition\s*math|hendrycks[\s\-_]?math", "MATH"),
    (r"svamp", "SVAMP"),
    (r"asdiv", "ASDiv"),
    (r"aqua([\s\-_]?rat)?", "AQuA"),
    (r"mawps", "MAWPS"),
    (r"multi[\s\-_]?arith", "MultiArith"),
    (r"tabmwp", "TabMWP"),
    (r"minerva([\s\-_]?math)?", "Minerva-Math"),
    (r"^gsm[\s\-_]?1k$", "GSM1k"),
    (r"^gsm[\s\-_]?symbolic$", "GSM-Symbolic"),
    (r"^aime[\s\-_]?(20)?24$", "AIME24"),
    (r"^aime[\s\-_]?(20)?25$", "AIME25"),
    (r"^amc[\s\-_]?(20)?23$", "AMC23"),
    (r"^olympiad[\s\-_]?bench$", "OlympiadBench"),
    (r"^mathqa$", "MathQA"),
]


# Words that may follow a benchmark name and do not change it ("GSM8K (test)", "MATH 4-shot").
_DS_TAIL = re.compile(r"\s*(\(.*\)|\btest\b|\bset\b|\bacc(uracy)?\b|\d+[\s\-]?shot|zero[\s\-]?shot|few[\s\-]?shot|[%*\u2020\u2021])\s*$")


def _strip_tails(name: str) -> str:
    n = (name or "").strip().lower()
    prev = None
    while n != prev:  # strip tails one at a time
        prev, n = n, _DS_TAIL.sub("", n).strip()
    return n


def dataset(name: str) -> str | None:
    """The canonical benchmark, or None. The whole name must match: 'Ko-GSM8K', 'GSM8K-SEM' and
    'MATH Number Theory' are other benchmarks (a translation, a changed copy, a subset) and are dropped."""
    n = _strip_tails(name)
    if _PROFILE != "math":
        return _general_dataset(name, n)
    for pat, canon in DATASETS:
        m = re.search(pat, n)
        if m and m.start() == 0 and m.end() == len(n):
            return canon
    return None  # outside the area: dropped


# General profile: tails that do not change the benchmark. A tail with a number in it ('128k', 'v2', 'hard')
# names a variant or a setting, so it stays in the name: 'RULER (128k)' -> 'RULER 128k', not 'RULER'.
_DS_TAIL_GENERAL = re.compile(
    r"\s*(\((test|dev|val|validation|acc(uracy)?|em|f1|%|avg\.?|full)\)|\btest\b|\bset\b|\bacc(uracy)?\b|"
    r"\d+[\s\-]?shot|zero[\s\-]?shot|few[\s\-]?shot|[%*\u2020\u2021])\s*$", re.I)


def is_benchmark_name(name: str) -> bool:
    """True when the text names a known benchmark (the math list, or the topic's own list). Used to find
    transposed tables, where the row label is a benchmark. Benchmarks taken by accept_other_benchmarks do not count."""
    global _ACCEPT_OTHER
    keep, _ACCEPT_OTHER = _ACCEPT_OTHER, False
    try:
        return dataset(name) is not None
    finally:
        _ACCEPT_OTHER = keep


def _general_dataset(raw: str, stripped: str) -> str | None:
    n = (raw or "").strip()
    prev = None
    while n != prev:
        prev, n = n, _DS_TAIL_GENERAL.sub("", n).strip()
    sq = _squash(n)
    if not sq:
        return None
    if sq in _ALIASES:
        return _ALIASES[sq]
    # 'NIAH 4k' -> 'Needle in a Haystack 4k': a listed benchmark plus a variant
    for alias in sorted(_ALIASES, key=len, reverse=True):
        if len(alias) >= 3 and sq.startswith(alias):
            return f"{_ALIASES[alias]} {sq[len(alias):]}"
    if _ACCEPT_OTHER:
        return re.sub(r"\s+", " ", n)[:60]  # a benchmark the plan did not list: keep the name as written
    return None


# ---- metrics ----------------------------------------------------------------------------------
NOT_A_SCORE = re.compile(
    r"drop|delta|\u0394|change|gain|improv|diff|error|loss|ppl|perplex|token|length|len\b|time|latency|speed|"
    r"cost|ratio|\bpdr\b|non[\s\-]?determinism|calls|steps|flops|memory|#|count|std|variance|rank", re.I)


# Scores that are not answer accuracy: output format (valid JSON, parse rate) and calibration (ECE, Brier, AUROC).
NOT_ACCURACY = re.compile(
    r"output[\s\-_.]*acc|json|valid|pars(e|ing|able)|format|\bece\b|brier|calibrat|auroc|\bauc\b", re.I)


# General profile: plain synonyms of one metric. Everything else keeps its own name.
METRIC_SYNONYMS = [
    (r"^(acc|acc\.|accuracy|top[\s\-]?1([\s\-]?acc(uracy)?)?)$", "accuracy"),
    (r"^(em|exact[\s\-_]?match(es)?|exact)$", "exact-match"),
    (r"^(f1|f[\s\-_]?1[\s\-_]?score|f[\s\-_]?score|f1[\s\-_]?\(?%?\)?)$", "f1"),
    (r"^(macro[\s\-_]?f1|f1[\s\-_]?macro)$", "macro-f1"),
    (r"^(micro[\s\-_]?f1|f1[\s\-_]?micro)$", "micro-f1"),
    (r"^(rouge[\s\-_]?l|rougel|r[\s\-_]?l)$", "rouge-l"),
    (r"^(rouge[\s\-_]?1|r[\s\-_]?1)$", "rouge-1"), (r"^(rouge[\s\-_]?2|r[\s\-_]?2)$", "rouge-2"),
    (r"^bleu([\s\-_]?4)?$", "bleu"),
    (r"^(ndcg)[\s\-_]?@?[\s\-_]?(\d+)$", r"ndcg@\2"), (r"^(recall|r)[\s\-_]?@[\s\-_]?(\d+)$", r"recall@\2"),
    (r"^(precision|p)[\s\-_]?@[\s\-_]?(\d+)$", r"precision@\2"), (r"^(mrr)[\s\-_]?@?[\s\-_]?(\d*)$", r"mrr@\2"),
    (r"^(hit|hits)[\s\-_]?@[\s\-_]?(\d+)$", r"hits@\2"),
    (r"^(win[\s\-_]?rate|wr)$", "win-rate"), (r"^(lc[\s\-_]?win[\s\-_]?rate|lc[\s\-_]?wr)$", "lc-win-rate"),
    (r"^(success[\s\-_]?rate|sr|success)$", "success-rate"),
    (r"^((avg\.?|average|mean)[\s\-_]?acc(uracy)?|acc(uracy)?[\s\-_]?(avg\.?|average|mean))$", "accuracy"),
    # A plain score with no name is the benchmark's own score; an average over its parts is the same number.
    (r"^(score|scores|overall|total|avg\.?|average|mean|(avg\.?|average|mean|overall)[\s\-_]?(score|perf(ormance)?)|"
     r"score[\s\-_]?(avg\.?|average|mean))$", "score"),
]
_METRIC_TAIL = re.compile(r"\s*(\(.*?\)|%|\u2191|\u2193|\^?\{?\\?(uparrow|downarrow)\}?|\$|\bscore\b(?=.)|[*\u2020\u2021])\s*$", re.I)


def _general_metric(name: str, sampling: str | None) -> str:
    n = (name or "").strip().lower()
    prev = None
    while n != prev:
        prev, n = n, _METRIC_TAIL.sub("", n).strip()
    m = re.search(r"pass\s*@\s*(\d+)", n)
    if m:
        return f"pass@{m.group(1)}"
    m = re.search(r"maj\s*@?\s*(\d+)", f"{n} {(sampling or '').lower()}")
    if m:
        return f"maj@{m.group(1)}"
    for pat, canon in METRIC_SYNONYMS:
        mm = re.match(pat, n)
        if mm:
            return mm.expand(canon).rstrip("@") if "\\" in canon else canon
    return re.sub(r"[^a-z0-9@.+]+", "-", n).strip("-")[:40] or "score"


def metric(name: str, sampling: str | None) -> str | None:
    """A score key, or None for a number that is not a score (a drop, a rate of errors, tokens)
    or a score of something other than the answer (output format, calibration)."""
    if NOT_A_SCORE.search(name or "") or NOT_ACCURACY.search(name or ""):
        return None
    if _PROFILE != "math":
        return _general_metric(name, sampling)
    n = f"{name or ''} {sampling or ''}".lower()
    m = re.search(r"maj\s*@?\s*(\d+)|majority\D*(\d+)", n)
    if m:
        return f"maj@{m.group(1) or m.group(2)}"
    m = re.search(r"pass\s*@\s*(\d+)", n)
    if m and m.group(1) != "1":
        return f"pass@{m.group(1)}"
    m = re.search(r"best[\s\-]of[\s\-]?(\d+)|bo(\d+)", n)
    if m:
        return f"best-of-{m.group(1) or m.group(2)}"
    if "self-consistency" in n or re.search(r"\bsc\b", n):
        return "maj@k"
    return "accuracy"  # accuracy, exact match, solve rate and pass@1 are the same top-1 measure


# ---- models -----------------------------------------------------------------------------------
FAMILIES = [
    (r"gpt[\s\-]?4o[\s\-]?mini", "gpt-4o-mini"),
    (r"gpt[\s\-]?4o", "gpt-4o"),
    (r"gpt[\s\-]?4[\s\-]?turbo", "gpt-4-turbo"),
    (r"gpt[\s\-]?4", "gpt-4"),
    (r"gpt[\s\-]?3\.5|chatgpt|turbo[\s\-]?3\.5", "gpt-3.5-turbo"),
    (r"text[\s\-]?davinci[\s\-]?00(\d)", r"text-davinci-00\1"),
    (r"code[\s\-]?davinci[\s\-]?002", "code-davinci-002"),
    (r"o1[\s\-]?mini", "o1-mini"), (r"o1[\s\-]?preview", "o1-preview"), (r"\bo3[\s\-]?mini", "o3-mini"),
    (r"claude[\s\-]?3\.5[\s\-]?sonnet", "claude-3.5-sonnet"), (r"claude[\s\-]?3[\s\-]?opus", "claude-3-opus"),
    (r"claude[\s\-]?(opus|sonnet|haiku)[\s\-]?(\d(\.\d)?)", r"claude-\1-\2"), (r"claude[\s\-]?3\.7[\s\-]?sonnet", "claude-3.7-sonnet"),
    (r"claude[\s\-]?2", "claude-2"), (r"claude[\s\-]?instant", "claude-instant"),
    (r"gemini[\s\-]?1\.5[\s\-]?pro", "gemini-1.5-pro"), (r"gemini[\s\-]?(1\.0[\s\-]?)?pro", "gemini-pro"),
    (r"gemini[\s\-]?ultra", "gemini-ultra"),
    (r"gemini[\s\-]?2\.5[\s\-]?(pro)", "gemini-2.5-pro"), (r"gemini[\s\-]?2\.5[\s\-]?(flash|f)[\s\-]?(lite|l)\b", "gemini-2.5-flash-lite"),
    (r"gemini[\s\-]?2\.5[\s\-]?(flash|f)\b", "gemini-2.5-flash"),
    (r"gemini[\s\-]?2(\.0)?[\s\-]?flash", "gemini-2.0-flash"),
    (r"gemini[\s\-]?1\.5[\s\-]?flash[\s\-]?8b", "gemini-1.5-flash-8b"), (r"gemini[\s\-]?1\.5[\s\-]?flash", "gemini-1.5-flash"),
    (r"gpt[\s\-]?5(\.\d)?[\s\-]?mini", r"gpt-5\1-mini"), (r"gpt[\s\-]?5\.(\d)", r"gpt-5.\1"), (r"gpt[\s\-]?5", "gpt-5"), (r"^o3$", "o3"), (r"grok[\s\-]?3", "grok-3"),
    (r"llama[\s\-]?4[\s\-]?(mav)", "llama-4-maverick"), (r"llama[\s\-]?4[\s\-]?scout", "llama-4-scout"),
    (r"llada[\s\-]?1\.5", "llada-1.5"), (r"llada[\s\-]?2(\.0)?[\s\-]?mini", "llada-2.0-mini"), (r"llada", "llada"),
    (r"dream[\s\-]?v?0?\.?\d*[\s\-]?7b|\bdream\b", "dream"),
    (r"phi[\s\-]?4", "phi-4"), (r"zephyr", "zephyr"),
    (r"palm[\s\-]?2", "palm-2"), (r"\bpalm\b", "palm"), (r"minerva", "minerva"),
    (r"code[\s\-]?llama", "codellama"),
    (r"llama[\s\-]?3\.2", "llama-3.2"), (r"llama[\s\-]?3\.1", "llama-3.1"), (r"llama[\s\-]?3", "llama-3"),
    (r"llama[\s\-]?2", "llama-2"), (r"llama[\s\-]?1|\bllama\b", "llama-1"),
    (r"mixtral", "mixtral-8x7b"), (r"mistral", "mistral"),
    (r"qwen[\s\-]?3", "qwen3"), (r"qwen[\s\-]?2\.5[\s\-]?math", "qwen2.5-math"), (r"qwen[\s\-]?2\.5", "qwen2.5"),
    (r"qwen[\s\-]?2[\s\-]?math", "qwen2-math"), (r"qwen[\s\-]?2", "qwen2"), (r"qwen[\s\-]?1\.5", "qwen1.5"),
    (r"qwen", "qwen"),
    (r"deepseek[\s\-]?math", "deepseek-math"), (r"deepseek[\s\-]?coder", "deepseek-coder"),
    (r"deepseek[\s\-]?r1", "deepseek-r1"), (r"deepseek[\s\-]?v3", "deepseek-v3"), (r"deepseek", "deepseek-llm"),
    (r"gemma[\s\-]?3", "gemma-3"), (r"gemma[\s\-]?2", "gemma-2"), (r"gemma", "gemma"),
    (r"phi[\s\-]?3\.5[\s\-]?mini", "phi-3.5-mini"), (r"phi[\s\-]?3\.5[\s\-]?moe", "phi-3.5-moe"), (r"phi[\s\-]?3\.5", "phi-3.5"), (r"phi[\s\-]?3[\s\-]?(mini|small|medium)", r"phi-3-\1"), (r"phi[\s\-]?3", "phi-3"), (r"phi[\s\-]?2", "phi-2"),
    (r"falcon", "falcon"), (r"vicuna", "vicuna"), (r"internlm[\s\-]?2", "internlm2"), (r"internlm", "internlm"),
    (r"yi[\s\-]", "yi"), (r"baichuan[\s\-]?2", "baichuan-2"), (r"galactica", "galactica"),
    (r"flan[\s\-]?t5", "flan-t5"), (r"\bt5\b", "t5"), (r"gpt[\s\-]?j", "gpt-j"), (r"gpt[\s\-]?neo", "gpt-neo"),
    (r"olmo", "olmo"), (r"starcoder", "starcoder"),
]
# Named math models: these are systems, not prompt styles.
DERIVED = [
    (r"wizard[\s\-]?math", "wizardmath"), (r"meta[\s\-]?math", "metamath"), (r"mammoth", "mammoth"),
    (r"tora\b", "tora"), (r"mathcoder", "mathcoder"), (r"llemma", "llemma"), (r"math[\s\-]?shepherd", "math-shepherd"),
    (r"openmath", "openmath"), (r"numina", "numinamath"), (r"internlm[\s\-]?math", "internlm-math"),
    (r"rft\b", "rft"), (r"mugglemath", "mugglemath"), (r"xwin[\s\-]?math", "xwin-math"),
]
SIZE = re.compile(r"(\d+(?:\.\d+)?)\s*([bm])\b", re.I)
VARIANT = re.compile(r"\b(instruct|chat|it|base|sft|rl|reasoning|mini)\b", re.I)
# Prompt styles go to the Setup node, not to the model name.
PROMPT_STYLES = re.compile(
    r"^(cot|chain[\s\-]of[\s\-]thoughts?|few[\s\-]shot|zero[\s\-]shot|standard|direct|vanilla|baseline|"
    r"greedy|self[\s\-]consistency|sc|pot|program[\s\-]of[\s\-]thoughts?|pal|plan[\s\-]and[\s\-]solve|"
    r"ps|ps\+|least[\s\-]to[\s\-]most|zero[\s\-]shot[\s\-]cot|few[\s\-]shot[\s\-]cot|io|prompting)$", re.I)


def _size(text: str) -> str:
    m = SIZE.search(text or "")
    if not m:
        return ""
    num = m.group(1).rstrip("0").rstrip(".") if "." in m.group(1) else m.group(1)
    return f"-{num}{m.group(2).lower()}"


def model(text: str | None) -> str | None:
    """'LLaMA 2 (7B) Chat' -> 'llama-2-7b-chat'. None when no known family is found."""
    if not text:
        return None
    t = text.lower().replace("_", " ")
    for pat, canon in (DERIVED if _PROFILE == "math" else []):
        m = re.search(pat, t)
        if m:
            # 'Mistral-MetaMath-7B' -> 'metamath@mistral-7b': the same recipe on two base models is two systems
            rest = (t[:m.start()] + " " + t[m.end():]).replace("qa", " ")
            base = _family(rest)
            return f"{canon}@{base}" if base else f"{canon}{_size(t)}"
    return _family(t)


def _family(t: str) -> str | None:
    for pat, canon in FAMILIES:
        m = re.search(pat, t)
        if m:
            name = m.expand(canon) if "\\" in canon else canon
            if name in ("mixtral-8x7b",) or name.startswith(("gpt-", "text-", "code-davinci", "o1", "o3",
                                                              "claude", "gemini", "palm")):
                size = "" if name not in ("palm",) else _size(t)
            else:
                size = _size(t[m.end():] + " " + t)
            var = VARIANT.search(t[m.end():])
            v = f"-{var.group(1).lower()}" if var and var.group(1).lower() in ("instruct", "chat", "it", "reasoning", "mini") else ""
            return f"{name}{size}{v}"
    return None


def is_prompt_style(technique: str | None) -> bool:
    return not technique or bool(PROMPT_STYLES.match(technique.strip()))


def system(row: dict, proposed_method: str | None) -> tuple[str, str | None, str]:
    """Return (system key, base model key, display name) for a result row."""
    base = model(row.get("base_model")) or model(row.get("row_label"))
    tech = (row.get("technique") or "").strip()
    if row.get("is_this_paper"):
        name = proposed_method or tech or row.get("row_label") or "proposed"
        key = _slug(name) + (f"@{base}" if base else "")
        return key, base, f"{name}" + (f" ({base})" if base else "")
    derived = model(row.get("row_label")) if model(row.get("row_label")) != base else None
    if derived and _PROFILE == "math" and any(re.search(p, derived) for p, _ in DERIVED):
        return derived, base, derived
    if is_prompt_style(tech) and base:
        return base, base, base
    if base and tech:
        return f"{_slug(tech)}@{base}", base, f"{tech} ({base})"
    label = row.get("row_label") or tech or "unknown"
    return _slug(label), base, label


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9.+@]+", "-", s.lower()).strip("-")[:80] or "unknown"


def setup(row: dict) -> tuple[str, dict]:
    shots = row.get("shots")
    cot = row.get("cot")
    tech = (row.get("technique") or "").strip()
    style = tech.lower() if tech and is_prompt_style(tech) else None
    tool = row.get("tool_use")
    sampling = (row.get("sampling") or "").lower() or None
    setting = re.sub(r"\s+", " ", (row.get("setting") or "").strip().lower()) or None
    parts = [
        f"{shots}-shot" if shots is not None else "shots?",
        "CoT" if cot else ("no-CoT" if cot is False else "CoT?"),
        sampling or "decoding?",
        "tools" if tool else ("no-tools" if tool is False else "tools?"),
    ]
    if style and style not in ("cot", "few-shot", "zero-shot", "chain-of-thought", "greedy", "standard"):
        parts.append(style)
    if setting:
        parts.append(setting)
    return " · ".join(parts), {"shots": shots, "cot": cot, "sampling": sampling, "tool_use": tool, "style": style,
                                "setting": setting}


def scale_values(rows: list[dict]) -> None:
    """Put fractions on the percent scale when all numbers of one metric in a table are fractions (0.568 -> 56.8).
    Grouped by (table, metric), not by table: a table can hold fractions next to other numbers (tokens, nats)."""
    by_table: dict[tuple, list[dict]] = {}
    for r in rows:
        by_table.setdefault((r["table_n"], (r.get("metric") or "").strip().lower()), []).append(r)
    for rs in by_table.values():
        if rs and all(0 <= r["value"] <= 1.0 for r in rs) and any(r["value"] not in (0, 1) for r in rs):
            for r in rs:
                r["value_pct"] = round(r["value"] * 100, 4)
                r["scaled"] = True
        else:
            for r in rs:
                r["value_pct"] = r["value"]
                r["scaled"] = False
