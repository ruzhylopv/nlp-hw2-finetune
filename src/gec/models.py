import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

GEMMA_TAG, QWEN_TAG = "google/gemma-3-4b-it", "Qwen/Qwen3-8B"

# for reproducible results.
REVISIONS = {
    GEMMA_TAG: "093f9f388b31de276ce2de164bdc2081324b9767",
    QWEN_TAG: "b968826d9c46dd6066d109eabc6255188de91218",
}

def get_device() -> str:
    """The fastest available device: CUDA GPU, Apple GPU, then CPU."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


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


def ntoks(tokenizer, text):
    """Number of tokens in a text, without special tokens."""
    return len(tokenizer.encode(text, add_special_tokens=False))


def correct_in_batches(correct, sources: list[str], batch_size) -> list[str]:
    """Run a batch correction function over all texts, with a progress bar."""
    predictions = []
    for start in tqdm(range(0, len(sources), batch_size), unit="batch"):
        predictions += correct(sources[start:start + batch_size])
    return predictions


class Corrector:
    def __init__(self, tag, device, system_prompt, model=None):
        """Loads the base model, unless an already loaded (e.g. fine-tuned) model is given."""
        self.model = model if model is not None else load_model(tag, device)
        self.tokenizer = load_tokenizer(tag)
        self.device = device
        self.system_prompt = system_prompt

        self.tokenizer.padding_side = "left"

    def _tokenize_batch(self, sources: list[str]):
        prompts = [
            encode_prompt(self.tokenizer, self.system_prompt, source, tokenize=False)
            for source in sources
        ]
        return self.tokenizer(
            prompts, padding=True, add_special_tokens=False, return_tensors="pt"
        ).to(self.device)

    def correct(self, sources: list[str]) -> list[str]:
        """Correct a batch of texts, returned in the same order."""

        inputs = self._tokenize_batch(sources)
        longest = max(ntoks(self.tokenizer, source) for source in sources)

        with torch.inference_mode():
            outputs = self.model.generate(**inputs, max_new_tokens=longest * 2, do_sample=False)

        new_tokens = outputs[:, inputs["input_ids"].shape[1]:]
        texts = self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
 
        return [text.strip() or source for text, source in zip(texts, sources)]
