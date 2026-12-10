import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

GEMMA_TAG, QWEN_TAG = "google/gemma-3-4b-it", "Qwen/Qwen3-8B"

# for reproducible results.
REVISIONS = {
    GEMMA_TAG: "093f9f388b31de276ce2de164bdc2081324b9767",
    QWEN_TAG: "b968826d9c46dd6066d109eabc6255188de91218",
}

def load_model(tag, device):
    model = AutoModelForCausalLM.from_pretrained(
        tag, revision=REVISIONS.get(tag), dtype="auto"
    ).to(device)
    model.eval()
    return model


def load_tokenizer(tag):
    return AutoTokenizer.from_pretrained(tag, revision=REVISIONS.get(tag))


def encode_prompt(tokenizer, system_prompt, source, **kwargs):
    """Format one text with the chat template; shared by inference and training."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": source},
    ]

    return tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, enable_thinking=False, **kwargs
    )

class Corrector:
    def __init__(self, tag, device, system_prompt):
        self.model = load_model(tag, device)
        self.tokenizer = load_tokenizer(tag)
        self.device = device
        self.system_prompt = system_prompt

    def correct(self, source: str) -> str:
        inputs = encode_prompt(
            self.tokenizer, self.system_prompt, source, return_dict=True, return_tensors="pt"
        ).to(self.device)

        source_len = len(self.tokenizer.encode(source, add_special_tokens=False))
        with torch.inference_mode():
            output = self.model.generate(
                **inputs, max_new_tokens=int(source_len * 2), do_sample=False
            )
        new_tokens = output[0, inputs["input_ids"].shape[1]:]
        # The metric rejects empty predictions, so fall back to the source.
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip() or source
