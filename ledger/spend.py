"""LLM spend log with a hard cap. Every Claude call in this repo goes through `record` and `check`."""
from __future__ import annotations

import json
import os
import time

from .paths import DATA

LOG = DATA / "spend.jsonl"
CAP_USD = float(os.environ.get("LEDGER_CAP_USD", "9.50"))  # project budget is 10 USD; keep a margin

# USD per 1M tokens (Anthropic list prices, 2026-11). Batch requests cost half.
PRICES = {
    "claude-haiku-5-5": {"in": 0.10, "out": 0.50, "cache_read": 0.01, "cache_write": 0.125},
    "claude-sonnet-5-5": {"in": 2.00, "out": 10.00, "cache_read": 0.10, "cache_write": 2.50},
    "claude-opus-5-5": {"in": 4.00, "out": 20.00, "cache_read": 0.20, "cache_write": 5.00},
}


class BudgetExceeded(RuntimeError):
    pass


def total() -> float:
    if not LOG.exists():
        return 0.0
    return sum(json.loads(l)["usd"] for l in LOG.read_text().splitlines() if l.strip())


def cost(model: str, usage, batch: bool = False) -> float:
    p = PRICES[model]
    u = usage if isinstance(usage, dict) else usage.model_dump()
    usd = (
        (u.get("input_tokens") or 0) * p["in"]
        + (u.get("output_tokens") or 0) * p["out"]
        + (u.get("cache_read_input_tokens") or 0) * p["cache_read"]
        + (u.get("cache_creation_input_tokens") or 0) * p["cache_write"]
    ) / 1e6
    return usd * (0.5 if batch else 1.0)


def check(planned_usd: float = 0.0) -> None:
    spent = total()
    if spent + planned_usd > CAP_USD:
        raise BudgetExceeded(f"LLM spend {spent:.4f} USD + planned {planned_usd:.4f} USD > cap {CAP_USD:.2f} USD")


def record(step: str, model: str, usage, batch: bool = False, note: str = "") -> float:
    usd = cost(model, usage, batch)
    u = usage if isinstance(usage, dict) else usage.model_dump()
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as fh:
        fh.write(json.dumps({
            "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "step": step, "model": model,
            "batch": batch, "input_tokens": u.get("input_tokens"), "output_tokens": u.get("output_tokens"),
            "cache_read": u.get("cache_read_input_tokens"), "usd": round(usd, 6), "note": note,
        }) + "\n")
    return usd


if __name__ == "__main__":
    print(f"spent {total():.4f} USD of cap {CAP_USD:.2f} USD")
