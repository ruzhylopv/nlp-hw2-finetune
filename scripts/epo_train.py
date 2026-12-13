"""
Preference tuning with two methods:
    1. DPO (Direct Preference Optimization), as a baseline
    2. EPO (https://aclanthology.org/2025.coling-main.229/)
"""

import argparse
import json
from pathlib import Path

from peft import PeftModel
from transformers import TrainerCallback, set_seed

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
parser.add_argument("--run-name", help="default: the method name; epoch N is saved to outputs/<run-name>_epN")
parser.add_argument("--sft-adapter", type=Path, default=OUTPUT_DIR / "sweep" / "ep2_r32_lr0.0002")
parser.add_argument("--pairs", default="EPO_sampled_k6_ad_ep2_r32_lr0.0002.jsonl", help="file from sample_epo.py, in the data folder")
parser.add_argument("--under-share", type=float, help="e.g. 0.7: reject underediting samples in 70%% of the pairs")
parser.add_argument("--resume", type=Path, help="continue from a saved adapter, e.g. outputs/epo")
parser.add_argument("--beta", type=float, default=0.5)
parser.add_argument("--sft-weight", type=float, default=0.0, help="adds this * SFT loss on the chosen text; 0 = plain DPO/EPO")
parser.add_argument("--lr", type=float, default=5e-6)
parser.add_argument("--epochs", type=int, default=1, help="with --resume: how many more")
parser.add_argument("--grad-accum", type=int, default=8)
parser.add_argument("--max-steps", type=int, default=-1, help="-1 = no limit; otherwise train on the longest pairs")
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

method = METHODS[args.method]
args.margin = method["margin"]
run_name = args.run_name or args.method
set_seed(args.seed)

epochs_before = 0
if args.resume:
    earlier = json.loads((args.resume / "args.json").read_text())
    epochs_before = int(earlier.get("total_epochs", earlier["epochs"]))


class SaveEveryEpoch(TrainerCallback):
    def on_epoch_end(self, training_args, state, control, model, **kwargs):
        total_epochs = epochs_before + round(state.epoch)
        output_dir = OUTPUT_DIR / f"{run_name}_ep{total_epochs}"
        model.save_pretrained(output_dir / "without_sft")
        join_adapters(args.sft_adapter, output_dir / "without_sft", output_dir)
        settings = {**vars(args), "total_epochs": total_epochs}
        (output_dir / "args.json").write_text(json.dumps(settings, indent=2, default=str))


# 1. Data
tokenizer = load_tokenizer(QWEN_TAG)
examples = build_epo_examples(tokenizer, build_dataset(custom=False, filename=args.pairs, under_share=args.under_share), alpha=method["alpha"], gamma=method["gamma"])
if args.max_steps > 0:
    examples.sort(key=lambda pair: -(len(pair["chosen_ids"]) + len(pair["rejected_ids"])))
    examples = examples[:args.max_steps * args.grad_accum]

# 2. Model: the SFT model (the reference) + LoRA for DPO/EPO, new or from an earlier run
model = merge_adapter(load_model(QWEN_TAG, get_device()), args.sft_adapter)
if args.resume:
    model = PeftModel.from_pretrained(model, args.resume / "without_sft", is_trainable=True)
else:
    model = add_lora(model, rank=32, alpha=64)

# 3. Train, saving the adapter after every epoch
trainer = make_epo_trainer(model, examples, OUTPUT_DIR / run_name, args)
trainer.add_callback(SaveEveryEpoch())
trainer.train()
