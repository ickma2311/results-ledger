import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("LEDGER_DATA", ROOT / "data"))
RAW = DATA / "raw"
STORE = Path(os.environ.get("LEDGER_STORE", DATA / "ledger.rl"))
# One spend log for all topics, so the budget cap covers every graph.
SPEND_LOG = Path(os.environ.get("LEDGER_SPEND_LOG", ROOT / "data" / "spend.jsonl"))
