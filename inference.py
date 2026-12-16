import argparse
from pathlib import Path

import pandas as pd

from gec.data import save_submission
from gec.lora import merge_adapter
from gec.metric import edit_counts, edit_metrics
from gec.models import QWEN_TAG, Corrector, correct_in_batches, get_device, load_model
from gec.paths import OUTPUT_DIR
from gec.prompts import load_prompt

ROOT = Path(__file__).resolve().parent

parser = argparse.ArgumentParser()
parser.add_argument("--input", type=Path, required=True)
parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "inference.csv")
parser.add_argument("--limit", type=int, default=0)
parser.add_argument("--adapter", type=Path, default=ROOT / "adapter")
parser.add_argument("--batch-size", type=int, default=4)
args = parser.parse_args()

if not (args.adapter / "adapter_model.safetensors").is_file():
    raise SystemExit(f"no adapter in {args.adapter}")

df = pd.read_csv(args.input)
if args.limit:
    df = df.head(args.limit)

device = get_device()
model = merge_adapter(load_model(QWEN_TAG, device), args.adapter)

corrector = Corrector(QWEN_TAG, device, load_prompt("default"), model=model)

df = df.sort_values("source", key=lambda s: s.str.len(), ascending=False)
predictions = correct_in_batches(Corrector.correct, df["source"].tolist(), args.batch_size)

print(f"saved -> {save_submission(df['id'], predictions, args.output)}")
if "target" in df:
    metrics = edit_metrics(map(edit_counts, df["source"], df["target"], predictions))
    print("F1 {f1:.4f} | precision {precision:.4f} | recall {recall:.4f}".format(**metrics))