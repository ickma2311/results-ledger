"""Rule-based names: one key for each model, benchmark, metric and setup.

No LLM here: the rules are plain code, so a judge can read why two rows count as the same thing.
"""
from __future__ import annotations

import re

# ---- benchmarks -------------------------------------------------------------------------------
DATASETS = [
    (r"gsm[\s\-_]?hard", "GSM-Hard"),
    (r"gsm[\s\-_]?plus", "GSM-Plus"),
    (r"gsm[\s\-_]?8k|^gsm$", "GSM8K"),
    (r"math[\s\-_]?500", "MATH-500"),
    (r"^math$|^math\s*\(|competition\s*math|hendrycks|^math[\s\-_]?test", "MATH"),
    (r"svamp", "SVAMP"),
    (r"asdiv", "ASDiv"),
    (r"aqua", "AQuA"),
    (r"mawps", "MAWPS"),
    (r"multiarith", "MultiArith"),
    (r"tabmwp", "TabMWP"),
    (r"minerva", "Minerva-Math"),
]


def dataset(name: str) -> str | None:
    n = (name or "").strip().lower()
    for pat, canon in DATASETS:
        if re.search(pat, n):
            return canon
    return None  # outside the area: dropped


# ---- metrics ----------------------------------------------------------------------------------
def metric(name: str, sampling: str | None) -> str:
    n = f"{name or ''} {sampling or ''}".lower()
    m = re.search(r"maj\s*@\s*(\d+)|majority\D*(\d+)", n)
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
    (r"claude[\s\-]?2", "claude-2"), (r"claude[\s\-]?instant", "claude-instant"),
    (r"gemini[\s\-]?1\.5[\s\-]?pro", "gemini-1.5-pro"), (r"gemini[\s\-]?(1\.0[\s\-]?)?pro", "gemini-pro"),
    (r"gemini[\s\-]?ultra", "gemini-ultra"),
    (r"palm[\s\-]?2", "palm-2"), (r"\bpalm\b", "palm"), (r"minerva", "minerva"),
    (r"code[\s\-]?llama", "codellama"),
    (r"llama[\s\-]?3\.2", "llama-3.2"), (r"llama[\s\-]?3\.1", "llama-3.1"), (r"llama[\s\-]?3", "llama-3"),
    (r"llama[\s\-]?2", "llama-2"), (r"llama[\s\-]?1|\bllama\b", "llama-1"),
    (r"mixtral", "mixtral-8x7b"), (r"mistral", "mistral"),
    (r"qwen[\s\-]?2\.5[\s\-]?math", "qwen2.5-math"), (r"qwen[\s\-]?2\.5", "qwen2.5"),
    (r"qwen[\s\-]?2[\s\-]?math", "qwen2-math"), (r"qwen[\s\-]?2", "qwen2"), (r"qwen[\s\-]?1\.5", "qwen1.5"),
    (r"qwen", "qwen"),
    (r"deepseek[\s\-]?math", "deepseek-math"), (r"deepseek[\s\-]?coder", "deepseek-coder"),
    (r"deepseek[\s\-]?r1", "deepseek-r1"), (r"deepseek[\s\-]?v3", "deepseek-v3"), (r"deepseek", "deepseek-llm"),
    (r"gemma[\s\-]?2", "gemma-2"), (r"gemma", "gemma"),
    (r"phi[\s\-]?3", "phi-3"), (r"phi[\s\-]?2", "phi-2"),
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
VARIANT = re.compile(r"\b(instruct|chat|it|base|sft|rl)\b", re.I)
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
    for pat, canon in DERIVED + FAMILIES:
        m = re.search(pat, t)
        if m:
            name = m.expand(canon) if "\\" in canon else canon
            if name in ("mixtral-8x7b",) or name.startswith(("gpt-", "text-", "code-davinci", "o1", "o3",
                                                              "claude", "gemini", "palm")):
                size = "" if name not in ("palm",) else _size(t)
            else:
                size = _size(t[m.end():] + " " + t)
            var = VARIANT.search(t[m.end():])
            v = f"-{var.group(1).lower()}" if var and var.group(1).lower() in ("instruct", "chat", "it") else ""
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
    if derived and any(re.search(p, derived) for p, _ in DERIVED):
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
    parts = [
        f"{shots}-shot" if shots is not None else "shots?",
        "CoT" if cot else ("no-CoT" if cot is False else "CoT?"),
        sampling or "decoding?",
        "tools" if tool else ("no-tools" if tool is False else "tools?"),
    ]
    if style and style not in ("cot", "few-shot", "zero-shot", "chain-of-thought", "greedy", "standard"):
        parts.append(style)
    return " · ".join(parts), {"shots": shots, "cot": cot, "sampling": sampling, "tool_use": tool, "style": style}


def scale_values(rows: list[dict]) -> None:
    """Put fractions on the percent scale when a whole table uses fractions (0.568 -> 56.8)."""
    by_table: dict[int, list[dict]] = {}
    for r in rows:
        by_table.setdefault(r["table_n"], []).append(r)
    for rs in by_table.values():
        if rs and all(0 <= r["value"] <= 1.0 for r in rs) and any(r["value"] not in (0, 1) for r in rs):
            for r in rs:
                r["value_pct"] = round(r["value"] * 100, 4)
                r["scaled"] = True
        else:
            for r in rs:
                r["value_pct"] = r["value"]
                r["scaled"] = False
