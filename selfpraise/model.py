"""Model loading (Qwen + LoRA adapter) and chat formatting."""
import torch
from .config import SYS


def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def get_dtype(name, device):
    if name != "auto":
        return getattr(torch, name)
    if device == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def load_model(cfg, device):
    """Base model frozen + small LoRA adapter (the only trainable part).
    With the adapter switched off we get the ORIGINAL model back: that is the 'frozen judge'."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model
    tok = AutoTokenizer.from_pretrained(cfg.model)
    tok.padding_side = "left"          # needed for batched generation
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(cfg.model, torch_dtype=get_dtype(cfg.dtype, device))
    base.to(device)
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    model = get_peft_model(base, lora)
    model.eval()
    return model, tok


def chat(tok, user, system=SYS):
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
