"""EPO training: DPO with per-token weights and a margin (paper: aclanthology.org/2025.coling-main.229).
he pairs come from gec.epo.build_epo_examples.
"""

from statistics import fmean

import torch
import torch.nn.functional as F
from transformers import Trainer, TrainingArguments

from gec.models import get_device


def weighted_logprob(model, ids, weights) -> torch.Tensor:
    """How likely the model finds one text: the sum of weight * log-probability over its tokens.

    ids and weights cover the prompt too, but its weights are 0, so it adds nothing.
    """
    batch = torch.stack([ids])
    logits = model(input_ids=batch, use_cache=False).logits[0]  # (tokens, vocabulary)

    predictions = logits[:-1].float()
    next_tokens = ids[1:]
    next_weights = weights[1:]


    token_logprobs = -F.cross_entropy(predictions, next_tokens, reduction="none")

    return (token_logprobs * next_weights).sum()


class EPOTrainer(Trainer):
    """The reference model is `model` with its LoRA turned off, so merge the SFT adapter
    into the base model first, then add a fresh LoRA for EPO."""

    # Trainer must divide the loss by grad_accum; for a custom loss it may not by default.
    loss_is_scaled_for_ga = False

    def __init__(self, *args, beta, margin, sft_weight, **kwargs):
        super().__init__(*args, **kwargs)
        self.beta, self.margin, self.sft_weight = beta, margin, sft_weight
        self.history = []  # one dict per pair since the last log

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        chosen = inputs["chosen_ids"], inputs["chosen_weights"]
        rejected = inputs["rejected_ids"], inputs["rejected_weights"]

        with torch.no_grad(), model.disable_adapter():
            ref_chosen = weighted_logprob(model, *chosen)
            ref_rejected = weighted_logprob(model, *rejected)

        policy_chosen = weighted_logprob(model, *chosen)
        policy_rejected = weighted_logprob(model, *rejected)

        # log(policy / ref) = log policy - log ref
        reward_chosen = policy_chosen - ref_chosen
        reward_rejected = policy_rejected - ref_rejected

        z = self.beta * (reward_chosen - reward_rejected) - self.margin
        preference_loss = -F.logsigmoid(z)

        sft_loss = -policy_chosen
        loss = preference_loss + self.sft_weight * sft_loss

        self.history.append({
            "preference_loss": preference_loss.item(),
            "sft_loss": sft_loss.item(),
            "reward_chosen": reward_chosen.item(),
            "reward_rejected": reward_rejected.item(),
            "accuracy": float(z > 0),
        })
        return (loss, {}) if return_outputs else loss

    def log(self, logs, *args, **kwargs):
        """Add the averages over the steps since the last log."""
        if self.history:
            for name in self.history[0]:
                logs[name] = fmean(step[name] for step in self.history)
            self.history.clear()
        super().log(logs, *args, **kwargs)


def to_tensors(pairs) -> dict[str, torch.Tensor]:
    """Turn the lists of one pair into tensors."""
    pair = pairs[0]
    tensors = {}
    for name, values in pair.items():
        tensors[name] = torch.tensor(values)
    return tensors


def make_epo_trainer(model, examples, output_dir, args) -> EPOTrainer:

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        seed=args.seed,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.1,
        optim="adamw_torch",
        bf16=get_device() == "cuda" and torch.cuda.is_bf16_supported(),
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        remove_unused_columns=False,  # otherwise Trainer drops our columns
        logging_steps=10,
        save_strategy="no",
        report_to="none",
    )
    return EPOTrainer(model=model, args=training_args, train_dataset=examples, data_collator=to_tensors,
                      beta=args.beta, margin=args.margin, sft_weight=args.sft_weight)
