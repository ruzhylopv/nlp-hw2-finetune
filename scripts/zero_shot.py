"""Zero-shot grammatical error correction with a simple prompt.

    uv run scripts/zero_shot.py                 # score 20 val examples
    uv run scripts/zero_shot.py --limit 0       # score the whole val split
    uv run scripts/zero_shot.py --split test --limit 0   # make a submission
    uv run scripts/zero_shot.py --dry-run       # check the pipeline without a model
"""

import argparse

import torch
from tqdm import tqdm

from gec.data import load_test, load_train_val_split, save_submission
from gec.metric import edit_counts, edit_metrics
from gec.paths import OUTPUT_DIR
from gec.models import QWEN_TAG, Corrector

# same as on example
SYSTEM = (
    "Ти коректор українських текстів. Виправ лише граматичні, орфографічні та "
    "пунктуаційні помилки. Збережи зміст, стиль і поділ на абзаци. "
    "Якщо помилок немає, поверни текст без змін. Виведи лише повний виправлений текст."
)

parser = argparse.ArgumentParser()
parser.add_argument("--split", choices=["val", "test"], default="val")
parser.add_argument("--limit", type=int, default=20, help="number of examples, 0 = all")
parser.add_argument("--model", default=QWEN_TAG)
parser.add_argument("--batch-size", type=int, default=4)
parser.add_argument("--dry-run", action="store_true", help="skip the model, return sources unchanged")
args = parser.parse_args()

df = load_train_val_split()[1] if args.split == "val" else load_test()
if args.limit:
    df = df.head(args.limit)

if args.dry_run:
    correct = lambda batch: batch
else:
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    correct = Corrector(args.model, device, SYSTEM).correct

df = df.sort_values("source", key=lambda s: s.str.len(), ascending=False)
sources = df["source"].tolist()

predictions = []
for start in tqdm(range(0, len(sources), args.batch_size), unit="batch"):
    predictions += correct(sources[start:start + args.batch_size])

suffix = "_dry_run" if args.dry_run else ""
path = save_submission(df["id"], predictions, OUTPUT_DIR / f"zero_shot_{args.split}{suffix}.csv")
print(f"saved -> {path}")

if args.split == "val":
    metrics = edit_metrics(map(edit_counts, df["source"], df["target"], predictions))
    print("F1 {f1:.4f} | precision {precision:.4f} | recall {recall:.4f}".format(**metrics))
