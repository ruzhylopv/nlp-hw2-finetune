from peft import LoraConfig, get_peft_model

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
