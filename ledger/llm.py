"""One place that makes the Anthropic client.

The key comes from Claude_API_KEY (a copy in the shared cloud environment; the cloud removes the
name ANTHROPIC_API_KEY from sessions), else ANTHROPIC_API_KEY.
"""
from __future__ import annotations

import os

import anthropic


def client() -> anthropic.Anthropic:
    key = os.environ.get("Claude_API_KEY") or os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise SystemExit("No API key: set Claude_API_KEY or ANTHROPIC_API_KEY. "
                         "The graph queries work without a key.")
    return anthropic.Anthropic(api_key=key)
