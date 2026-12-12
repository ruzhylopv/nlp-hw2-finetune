"""The same predictions as predict.py, but generated with vLLM.
    uv run scripts/predict_vllm.py             # score 20 val examples
    uv run scripts/predict_vllm.py --limit 0 --adapter outputs/sweep/ep2_r32_lr0.0002   # a fine-tuned model
    uv run scripts/predict_vllm.py --split test --limit 0 --adapter outputs/sweep/ep2_r32_lr0.0002   # make a submission
"""

import argparse
import json
import sys
from pathlib import Path

# The gec package is not installed in the script's own environment.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

from gec.data import load_test, load_train_val_split, save_submission
from gec.metric import edit_counts, edit_metrics
from gec.models import QWEN_TAG, REVISIONS, encode_prompt, load_tokenizer, ntoks
from gec.paths import OUTPUT_DIR
from gec.prompts import load_prompt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", choices=["default", "rule_based"], default="default")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--limit", type=int, default=20, help="number of examples, 0 = all")
    parser.add_argument("--model", default=QWEN_TAG)
    parser.add_argument("--adapter", type=Path, help="LoRA adapter folder; use the prompt it was trained with")
    parser.add_argument("--gpu-memory", type=float, default=0.9, help="share of GPU memory vLLM may take")
    args = parser.parse_args()

    df = load_train_val_split()[1] if args.split == "val" else load_test()
    if args.limit:
        df = df.head(args.limit)
    sources = df["source"].tolist()

    system_prompt = load_prompt(args.prompt)
    tokenizer = load_tokenizer(args.model)
    prompts = [
        encode_prompt(tokenizer, system_prompt, source, tokenize=True, return_dict=False)
        for source in sources
    ]

    params = [
        SamplingParams(temperature=0, max_tokens=2 * ntoks(tokenizer, source))
        for source in sources
    ]

    lora_options, lora_request = {}, None
    if args.adapter:
        rank = json.loads((args.adapter / "adapter_config.json").read_text())["r"]
        lora_options = {"enable_lora": True, "max_lora_rank": rank}
        lora_request = LoRARequest(args.adapter.name, 1, str(args.adapter.resolve()))

    revision = REVISIONS.get(args.model)
    llm = LLM(
        args.model,
        revision=revision,
        tokenizer_revision=revision,
        max_model_len=max(len(prompt) + p.max_tokens for prompt, p in zip(prompts, params)),
        gpu_memory_utilization=args.gpu_memory,
        **lora_options,
    )

    outputs = llm.generate(
        [{"prompt_token_ids": prompt} for prompt in prompts], params, lora_request=lora_request
    )
    completions = [output.outputs[0] for output in outputs]
    predictions = [c.text.strip() or source for c, source in zip(completions, sources)]

    cut_off = sum(c.finish_reason == "length" for c in completions)
    if cut_off:
        print(f"warning: {cut_off} predictions hit the token limit and may be cut off or repetitive")

    name = args.adapter.name if args.adapter else "zero_shot"
    path = save_submission(df["id"], predictions, OUTPUT_DIR / f"{name}_{args.prompt}_{args.split}_vllm.csv")
    print(f"saved -> {path}")

    if args.split == "val":
        metrics = edit_metrics(map(edit_counts, df["source"], df["target"], predictions))
        print("F1 {f1:.4f} | precision {precision:.4f} | recall {recall:.4f}".format(**metrics))



if __name__ == "__main__":
    main()
