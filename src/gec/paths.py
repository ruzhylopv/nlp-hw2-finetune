import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

DATA_DIR = Path(os.getenv("DATA_DIR") or ROOT / "data" / "ukrainian-grammatical-error-correction-b-sc-2026-2")
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR") or ROOT / "outputs")
SPLITS_DIR = ROOT / "splits"
