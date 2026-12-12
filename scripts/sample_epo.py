# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["vllm==0.35.0", "pandas", "python-dotenv", "scikit-learn"]
# ///
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
from gec.data import load_train_val_split
from gec.models import QWEN_TAG, REVISIONS, encode_prompt, load_tokenizer, ntoks
from gec.paths import DATA_DIR
from gec.prompts import load_prompt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", default=4, type=int, help="how many examples to generate for each prompt")
    parser.add_argument("--prompt", choices=["default", "rule_based"], default="default")
    parser.add_argument("--limit", type=int, default=20, help="number of examples, 0 = all")
    parser.add_argument("--model", default=QWEN_TAG)
    parser.add_argument("--temperature",type=float, default=1.1, help="sampling temperature")
    parser.add_argument("--top-p", type=float, default=0.95, help="sample only from the most likely tokens with this total probability")
    parser.add_argument("--seed", type=int, default=67)
    parser.add_argument("--adapter", type=Path, required=True, help="LoRA adapter folder")
    parser.add_argument("--gpu-memory", type=float, default=0.9, help="share of GPU memory vLLM may take")
    args = parser.parse_args()


    df = load_train_val_split()[0]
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
        SamplingParams(temperature=args.temperature,
                       top_p=args.top_p,
                       n=args.k,
                       max_tokens=2 * ntoks(tokenizer, source),
                       seed=args.seed)
        for source in sources
    ]

    lora_options, lora_request = {}, None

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


    request_outputs = llm.generate(
        [{"prompt_token_ids": prompt} for prompt in prompts], params, lora_request=lora_request
    )
    #outputs is the list of RequestOutput objects of the length == len(prompts).
    #each of them has .prompt_token_ids, .outputs: list[CompletionOutput]
    #   completionOutput has .text (sample), token_ids, finish_reason, index (from 0 to k-1)
    results = []
    ids = df["id"]
    targets = df["target"]
    assert len(request_outputs) == len(df)
    for doc_id, source, target, request_output in zip(ids, sources, targets, request_outputs):
        results.append({
          "doc_id": doc_id,
          "source": source,
          "target": target,
          "samples": [{"text": out.text, "finish_reason": out.finish_reason} for out in request_output.outputs]
        })

    path = DATA_DIR / f"EPO_sampled_k{args.k}_t{args.temperature:g}_ad_{args.adapter.name}.jsonl"

    with path.open("w", encoding="utf-8") as f:
        for row in results:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"saved -> {path}")



if __name__ == "__main__":
    main()
