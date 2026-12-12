import json

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from safetensors.torch import load_file, save_file

PROJECTIONS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def get_target_modules(model) -> list[str]:
    """Full names of the attention and MLP projections of the language model.

    Gemma 3 also has a vision tower with q/k/v_proj layers; text-only LoRA skips them.
    """
    return [
        name for name, _ in model.named_modules()
        if name.split(".")[-1] in PROJECTIONS and "vision_tower" not in name
    ]


def add_lora(model, rank, alpha):
    config = LoraConfig(r=rank, lora_alpha=alpha,
                        task_type='CAUSAL_LM',
                        target_modules=get_target_modules(model),
                        lora_dropout=0.05)

    wrapped = get_peft_model(model, config)
    return wrapped


def merge_adapter(model, path):
    """Load a saved LoRA adapter onto the base model and fold it into the weights."""
    return PeftModel.from_pretrained(model, path).merge_and_unload()


def join_adapters(first, second, output_dir):
    """Join two LoRA adapters trained one after the other into a single one.

    A LoRA adds B @ A to a layer. Stacking the two A and the two B matrices gives
    B1 @ A1 + B2 @ A2, so the result has the sum of the ranks.
    """
    config, second_config = (json.loads((path / "adapter_config.json").read_text()) for path in (first, second))
    # alpha / rank scales the whole adapter, so it must be the same in both.
    assert config["lora_alpha"] / config["r"] == second_config["lora_alpha"] / second_config["r"]
    config["r"] += second_config["r"]
    config["lora_alpha"] += second_config["lora_alpha"]

    a, b = (load_file(path / "adapter_model.safetensors") for path in (first, second))
    assert a.keys() == b.keys()
    joined = {
        name: torch.cat([a[name], b[name]], dim=0 if "lora_A" in name else 1).contiguous()
        for name in a
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    save_file(joined, output_dir / "adapter_model.safetensors", metadata={"format": "pt"})
    (output_dir / "adapter_config.json").write_text(json.dumps(config, indent=2))
