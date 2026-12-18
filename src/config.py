from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "rawdata"
CHUNK_DIR = ROOT / "data" / "processdata"
EVAL_FILE = ROOT / "data" / "eval" / "evaluation.xlsx"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)