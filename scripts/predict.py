"""Zero-shot grammatical error correction with a simple prompt.

    uv run scripts/predict.py                 # score 20 val examples
    uv run scripts/predict.py --limit 0       # score the whole val split
    uv run scripts/predict.py --split test --limit 0   # make a submission
    uv run scripts/predict.py --dry-run       # check the pipeline without a model
    uv run scripts/predictt.py --limit 0 --adapter outputs/sweep/ep2_r32_lr0.0002   # a fine-tuned model
"""

import argparse
from pathlib import Path

from gec.data import load_test, load_train_val_split, save_submission
from gec.metric import edit_counts, edit_metrics
from gec.lora import merge_adapter
from gec.paths import OUTPUT_DIR
from gec.models import QWEN_TAG, Corrector, correct_in_batches, get_device, load_model
from gec.prompts import load_prompt


parser = argparse.ArgumentParser()
parser.add_argument("--prompt", choices=["default", "rule_based"], default="default")
parser.add_argument("--split", choices=["val", "test"], default="val")
parser.add_argument("--limit", type=int, default=20, help="number of examples, 0 = all")
parser.add_argument("--model", default=QWEN_TAG)
parser.add_argument("--batch-size", type=int, default=4)
parser.add_argument("--adapter", type=Path, help="LoRA adapter folder; use the prompt it was trained with")
parser.add_argument("--dry-run", action="store_true", help="skip the model, return sources unchanged")
args = parser.parse_args()

SYSTEM = load_prompt(args.prompt)

df = load_train_val_split()[1] if args.split == "val" else load_test()
if args.limit:
    df = df.head(args.limit)

if args.dry_run:
    correct = lambda batch: batch
else:
    device = get_device()
    model = load_model(args.model, device)
    if args.adapter:
        model = merge_adapter(model, args.adapter)
    correct = Corrector(args.model, device, SYSTEM, model=model).correct

df = df.sort_values("source", key=lambda s: s.str.len(), ascending=False)
sources = df["source"].tolist()

predictions = correct_in_batches(correct, sources, args.batch_size)

name = args.adapter.name if args.adapter else "zero_shot"
suffix = "_dry_run" if args.dry_run else ""
path = save_submission(df["id"], predictions, OUTPUT_DIR / f"{name}_{args.prompt}_{args.split}{suffix}.csv")
print(f"saved -> {path}")

if args.split == "val":
    metrics = edit_metrics(map(edit_counts, df["source"], df["target"], predictions))
    print("F1 {f1:.4f} | precision {precision:.4f} | recall {recall:.4f}".format(**metrics))
