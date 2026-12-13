"""LoRA supervised fine-tuning on the train part of the split.

    uv run scripts/lora_sft.py --run-name test --max-steps 2   # quick check of the whole loop
    uv run scripts/lora_sft.py --run-name qwen_sft_r16          # full run, 1 epoch
    uv run scripts/lora_sft.py --run-name qwen_sft_clean15 --clean-ratio 0.15
    (single run only. Will be run as a test before a sweep)
"""

import argparse
import json

from transformers import set_seed

from gec.data import add_identity_pairs, load_train, load_train_val_split
from gec.lora import add_lora
from gec.models import QWEN_TAG, get_device, load_model, load_tokenizer
from gec.paths import OUTPUT_DIR
from gec.prompts import load_prompt
from gec.sft import build_examples, make_trainer

parser = argparse.ArgumentParser()
parser.add_argument("--run-name", required=True, help="the adapter is saved to outputs/<run-name>")
parser.add_argument("--model", default=QWEN_TAG)
parser.add_argument("--prompt", choices=["default", "rule_based"], default="default")
parser.add_argument("--max-tokens", type=int, default=3072, help="longer examples are skipped")
parser.add_argument("--rank", type=int, default=16)
parser.add_argument("--alpha", type=int, default=32)
parser.add_argument("--epochs", type=float, default=1)
parser.add_argument("--max-steps", type=int, default=-1, help="-1 = no limit")
parser.add_argument("--lr", type=float, default=2e-4)
parser.add_argument("--grad-accum", type=int, default=8)
parser.add_argument("--clean-ratio", type=float, default=0, help="add target -> target copies of this share of train")
parser.add_argument("--full", action="store_true", help="train on train + val, for the final model (no val score possible)")
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

set_seed(args.seed)
output_dir = OUTPUT_DIR / args.run_name

train = load_train() if args.full else load_train_val_split()[0]
if args.clean_ratio:
    train = add_identity_pairs(train, args.clean_ratio, args.seed)
tokenizer = load_tokenizer(args.model)
examples = build_examples(tokenizer, load_prompt(args.prompt), train, args.max_tokens)

model = add_lora(load_model(args.model, get_device()), args.rank, args.alpha)
model.print_trainable_parameters()

make_trainer(model, tokenizer, examples, output_dir, args).train()

model.save_pretrained(output_dir)
(output_dir / "args.json").write_text(json.dumps(vars(args), indent=2))
print(f"saved adapter -> {output_dir}")
