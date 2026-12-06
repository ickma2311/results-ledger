import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("LEDGER_DATA", ROOT / "data"))
RAW = DATA / "raw"
STORE = Path(os.environ.get("LEDGER_STORE", DATA / "ledger.rl"))
