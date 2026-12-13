"""
EPO (Edit-Wise Preference Optimization)

The pipeline is:


1. Take a tuned SFT model with basic GEC capabilities.

2. Construct pairs:
    For each datapair (x, y) in training dataset (same that we used for SFT) do: 
        Treat y (target) as positive sentence y_w
        Sample `k` predicted negative sentence from model M_sft, and take y_l,
        as the one with longest edit distance from y_w
        (or, with under_share, a sample that clearly underedits or overedits)
    Now you have triples (x, y_w, y_l)

3. Perform EPO (weighted DPO), see epo_trainer.py
"""

from difflib import SequenceMatcher

from datasets import Dataset

from gec.data import load_dpo_pairs
from gec.diff import edit_spans
from gec.metric import TOKEN, edit_counts, normalize
from gec.models import encode_prompt
from gec.prompts import load_prompt


def build_epo_examples(tokenizer, dataset, max_tokens=3072, alpha=6.0, gamma=3.0) -> list[dict]:
    """Tokenize the pairs of build_dataset() and weight their edits.
    The default parameters are chosen from original EPO paper for Qwen model.
    """
    examples = []
    for pair in dataset:
        system, user = (message["content"] for message in pair["prompt"])
        chosen, rejected = pair["chosen"][0]["content"], pair["rejected"][0]["content"]

        prompt = encode_prompt(tokenizer, system, user, tokenize=True, return_dict=False)
        spans = edit_spans(chosen, rejected)
        chosen_ids, chosen_weights = tokenize_with_weights(tokenizer, chosen, [a for a, _ in spans], alpha, gamma)
        rejected_ids, rejected_weights = tokenize_with_weights(tokenizer, rejected, [b for _, b in spans], alpha, gamma)
        if len(prompt) + max(len(chosen_ids), len(rejected_ids)) > max_tokens:
            continue

        no_loss = [0.0] * len(prompt)
        examples.append({
            "chosen_ids": prompt + chosen_ids, "chosen_weights": no_loss + chosen_weights,
            "rejected_ids": prompt + rejected_ids, "rejected_weights": no_loss + rejected_weights,
        })

    print(f"EPO examples: {len(examples)} | skipped as too long: {len(dataset) - len(examples)}")
    return examples


def tokenize_with_weights(tokenizer, text, spans, alpha, gamma) -> tuple[list[int], list[float]]:
    """Token ids of a completion (with EOS) and their weights, given its edit spans.
    Spans describe integer intervals [i, k] -- the edits.
    First token of a span (pivot) gets weight alpha.
    Tokens i+1,...k get weight gamma
    Tokens outside the span get weight 1.
    The first token of an edit (the pivot) gets alpha, the rest of the edit gamma, other tokens 1.
    """
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = encoded["offset_mapping"] + [(len(text), len(text) + 1)]  # EOS
    weights = [1.0] * len(offsets)
    pivots = []
    for start, end in spans:
        if start == end:  # nothing on this side: use the next character
            end = start + 1

        first_token = None
        for i, (token_start, token_end) in enumerate(offsets):
            overlaps = token_start < end and token_end > start
            if not overlaps:
                continue
            if first_token is None:
                first_token = i
            weights[i] = gamma
        pivots.append(first_token)

    
    for i in pivots:
        weights[i] = alpha
    return encoded["input_ids"] + [tokenizer.eos_token_id], weights


def build_dataset(custom: bool, filename: str, under_share: float | None = None) -> Dataset:
    """Preference pairs in TRL's conversational format.

    under_share=None rejects the worst sample of each text. A number, e.g. 0.7, rejects
    an underediting sample in 70% of the pairs and an overediting one in the other 30%.
    """
    prompt = load_prompt("default")
    pairs = load_dpo_pairs(filename)
    examples = []
    counts = {"under": 0, "over": 0}
    for pair in pairs:
        target = pair["target"]
        samples = [
            sample["text"] for sample in pair["samples"]
            if not is_degenerate_sample(pair["source"], pair["target"], sample)
        ]
        if not samples:
            continue

        if under_share is None:
            rejected = pick_worst_sample(target, samples)
        else:
            rejected = pick_balanced_sample(pair["source"], target, samples, counts, under_share)
        if rejected is None:
            continue

        example = {
            "prompt": [
                {"role": "system", "content": prompt},
                {"role": "user", "content": pair["source"]},
            ],
            "chosen": [{"role": "assistant", "content": target}],
            "rejected": [{"role": "assistant", "content": rejected}],
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if custom:
            example["doc_id"] = pair["doc_id"]
        examples.append(example)

    print(f"Preference pairs: {len(examples)} | skipped, no usable sample: {len(pairs) - len(examples)}")
    if under_share is not None:
        print(f"Rejected texts: {counts['under']} underedit, {counts['over']} overedit")
    return Dataset.from_list(examples)

def is_degenerate_sample(source, target, sample):
    return (len(sample["text"].strip()) == 0 or
            sample["finish_reason"] != "stop" or
            not (0.7 <= len(sample["text"].strip()) / len(source) <= 1.3) or
            edit_distance(target, sample["text"].strip()) == 0)



def edit_distance(str1, str2) -> int:
    """Number of words and punctuation marks to insert, delete or replace to turn str1 into str2."""
    tokens1, tokens2 = TOKEN.findall(normalize(str1)), TOKEN.findall(normalize(str2))

    matcher = SequenceMatcher(None, tokens1, tokens2, autojunk=False)
    return sum(
        max(end1 - start1, end2 - start2)
        for operation, start1, end1, start2, end2 in matcher.get_opcodes()
        if operation != "equal"
    )

def pick_worst_sample(target, samples):
    """The sample text with the longest edit distance from the target."""
    return max(samples, key=lambda sample: edit_distance(target, sample))


def pick_sample(source, target, samples, kind):
    """The sample that underedits ("under") or overedits ("over") the most, None if none clearly does."""
    def score(sample):
        matched, wrong, missed = edit_counts(source, target, sample)
        return missed - wrong if kind == "under" else wrong - missed

    best = max(samples, key=score)
    return best if score(best) > 0 else None


def pick_balanced_sample(source, target, samples, counts, under_share):
    """One sample per text, of the kind we have too few of so far.
    """
    need_under = counts["under"] <= under_share * sum(counts.values())
    for kind in ("under", "over") if need_under else ("over", "under"):
        sample = pick_sample(source, target, samples, kind)
        if sample is not None:
            counts[kind] += 1
            return sample
    return None

