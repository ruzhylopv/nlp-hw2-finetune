"""
Preference tuning with two methods:
    1. DPO (Direct Preference Optimization), as a baseline
    2. EPO (https://aclanthology.org/2025.coling-main.229/)
"""

import argparse
import json
from pathlib import Path

from transformers import set_seed

from gec.epo import build_dataset, build_epo_examples
from gec.epo_trainer import make_epo_trainer
from gec.lora import add_lora, join_adapters, merge_adapter
from gec.models import QWEN_TAG, get_device, load_model, load_tokenizer
from gec.paths import OUTPUT_DIR


METHODS = {
    "dpo": {"alpha": 1.0, "gamma": 1.0, "margin": 0.0},
    "epo": {"alpha": 6.0, "gamma": 3.0, "margin": 1.0},
}

parser = argparse.ArgumentParser()
parser.add_argument("--method", choices=METHODS, required=True)
parser.add_argument("--run-name", help="default: the method name")
parser.add_argument("--sft-adapter", type=Path, default=OUTPUT_DIR / "sweep" / "ep2_r32_lr0.0002")
parser.add_argument("--beta", type=float, default=0.5)
parser.add_argument("--lr", type=float, default=5e-6)
parser.add_argument("--epochs", type=float, default=1)
parser.add_argument("--grad-accum", type=int, default=8)
parser.add_argument("--max-steps", type=int, default=-1, help="-1 = no limit; otherwise train on the longest pairs")
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

method = METHODS[args.method]
args.margin = method["margin"]
output_dir = OUTPUT_DIR / (args.run_name or args.method)
set_seed(args.seed)

# 1. Data
tokenizer = load_tokenizer(QWEN_TAG)
examples = build_epo_examples(tokenizer, build_dataset(custom=False), alpha=method["alpha"], gamma=method["gamma"])
if args.max_steps > 0:
    examples.sort(key=lambda pair: -(len(pair["chosen_ids"]) + len(pair["rejected_ids"])))
    examples = examples[:args.max_steps * args.grad_accum]

# 2. Model: the SFT model (the reference) + new LoRA for DPO/EPO
model = merge_adapter(load_model(QWEN_TAG, get_device()), args.sft_adapter)
model = add_lora(model, rank=32, alpha=64)

# 3. Train
make_epo_trainer(model, examples, output_dir, args).train()

# 4. Save
model.save_pretrained(output_dir / "without_sft")
join_adapters(args.sft_adapter, output_dir / "without_sft", output_dir)
(output_dir / "args.json").write_text(json.dumps({**vars(args), **method}, indent=2, default=str))
print(f"saved adapter -> {output_dir}")
