"""Small grid search for LoRA SFT: train on the train part, score each adapter on val.
:
    uv run scripts/lora_sweep.py --part 1
    uv run scripts/lora_sweep.py --part 2
    uv run scripts/lora_sweep.py --part 1 --max-steps 2 --limit 4   # quick check of the whole loop
"""

import argparse
import itertools
import json
import time

import pandas as pd
import torch
from transformers import set_seed

from gec.data import load_train_val_split, save_submission
from gec.metric import edit_counts, edit_metrics
from gec.lora import add_lora
from gec.models import QWEN_TAG, Corrector, correct_in_batches, get_device, load_model, load_tokenizer
from gec.paths import OUTPUT_DIR
from gec.prompts import load_prompt
from gec.sft import build_examples, make_trainer

GRID = list(itertools.product([2, 1], [32, 16], [1e-4, 2e-4]))  # epochs, rank, lr
PARTS = 2

parser = argparse.ArgumentParser()
parser.add_argument("--part", type=int, choices=range(1, PARTS + 1), required=True)
parser.add_argument("--model", default=QWEN_TAG)
parser.add_argument("--prompt", choices=["default", "rule_based"], default="default")
parser.add_argument("--max-tokens", type=int, default=3072, help="longer examples are skipped")
parser.add_argument("--max-steps", type=int, default=-1, help="-1 = no limit")
parser.add_argument("--grad-accum", type=int, default=8)
parser.add_argument("--batch-size", type=int, default=4, help="for generation on val")
parser.add_argument("--limit", type=int, default=0, help="number of val examples, 0 = all")
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

sweep_dir = OUTPUT_DIR / "sweep"
results_path = sweep_dir / f"results_part{args.part}.csv"

system_prompt = load_prompt(args.prompt)
train, val = load_train_val_split()
if args.limit:
    val = val.head(args.limit)
val = val.sort_values("source", key=lambda s: s.str.len(), ascending=False)

tokenizer = load_tokenizer(args.model)
examples = build_examples(tokenizer, system_prompt, train, args.max_tokens)

for epochs, rank, lr in GRID[args.part - 1::PARTS]:
    set_seed(args.seed)
    run_name = f"ep{epochs}_r{rank}_lr{lr:g}"
    output_dir = sweep_dir / run_name
    print(f"\n=== {run_name} ===")

    run_args = argparse.Namespace(**vars(args), epochs=epochs, rank=rank, alpha=2 * rank, lr=lr)
    start = time.time()

    model = add_lora(load_model(args.model, get_device()), rank, run_args.alpha)

    #=^..^= TRAIN  =^..^=   =^..^=    =^..^=    =^..^=    =^..^=    =^..^=
    trainer = make_trainer(model, tokenizer, examples, output_dir, run_args)
    trainer.train()
    model.save_pretrained(output_dir)
    (output_dir / "args.json").write_text(json.dumps(vars(run_args), indent=2))
    train_minutes = (time.time() - start) / 60


    model = model.merge_and_unload().eval()
    model.config.use_cache = True  # the trainer turned it off

    #=^..^= CORRECT  =^..^=   =^..^=    =^..^=    =^..^=    =^..^= 
    corrector = Corrector(args.model, get_device(), system_prompt, model=model)
    predictions = correct_in_batches(corrector.correct, val["source"].tolist(), args.batch_size)
    save_submission(val["id"], predictions, output_dir / "val_predictions.csv")

    #=^..^= EVALUATE  =^..^=   =^..^=    =^..^=    =^..^=    =^..^= 
    metrics = edit_metrics(map(edit_counts, val["source"], val["target"], predictions))
    print("F1 {f1:.4f} | precision {precision:.4f} | recall {recall:.4f}".format(**metrics))

    # One row per run, written at once, so a crash keeps the finished runs.
    row = {"run": run_name, "epochs": epochs, "rank": rank, "lr": lr,
           "f1": metrics["f1"], "precision": metrics["precision"], "recall": metrics["recall"],
           "train_minutes": round(train_minutes, 1)}
    pd.DataFrame([row]).to_csv(results_path, mode="a", header=not results_path.exists(), index=False)

    del model, corrector
    torch.cuda.empty_cache()
