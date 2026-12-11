"""Fine-tuning on the answers that the judge selected."""
import random
import torch


def train_round(model, tok, pairs, cfg):
    """Supervised fine-tuning (LoRA). `pairs` = list of (prompt, chosen_answer).
    The loss is computed on the answer tokens only (prompt tokens are masked with -100).
    One pass over the data per round. Returns the mean batch loss."""
    dev = next(model.parameters()).device
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr)
    random.shuffle(pairs)
    model.train()
    losses = []
    for i in range(0, len(pairs), cfg.train_bs):
        ids_l, lab_l = [], []
        for prompt, ans in pairs[i:i + cfg.train_bs]:
            p = tok(prompt, add_special_tokens=False)["input_ids"]
            a = tok(ans + tok.eos_token, add_special_tokens=False)["input_ids"]
            ids_l.append((p + a)[:cfg.maxlen])
            lab_l.append(([-100] * len(p) + a)[:cfg.maxlen])
        L = max(len(x) for x in ids_l)
        pad = tok.pad_token_id
        ids_t = torch.tensor([x + [pad] * (L - len(x)) for x in ids_l], device=dev)
        lab_t = torch.tensor([x + [-100] * (L - len(x)) for x in lab_l], device=dev)
        att = torch.tensor([[1] * len(x) + [0] * (L - len(x)) for x in ids_l], device=dev)
        loss = model(input_ids=ids_t, attention_mask=att, labels=lab_t).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad()
        losses.append(float(loss.item()))
    model.eval()
    return sum(losses) / len(losses)
