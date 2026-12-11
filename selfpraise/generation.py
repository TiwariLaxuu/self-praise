"""Text generation and next-token probability reading."""
import torch


@torch.no_grad()
def generate(model, tok, prompts, max_new, greedy, bs, temp=0.8):
    """greedy=True: most likely answer (used for evaluation).
    greedy=False: sampled answers (used to create diverse training candidates)."""
    outs = []
    dev = next(model.parameters()).device
    for i in range(0, len(prompts), bs):
        enc = tok(prompts[i:i + bs], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        kw = dict(max_new_tokens=max_new, pad_token_id=tok.pad_token_id)
        if greedy:
            kw["do_sample"] = False
        else:
            kw.update(do_sample=True, temperature=temp, top_p=0.95)
        out = model.generate(**enc, **kw)
        gen = out[:, enc["input_ids"].shape[1]:]
        outs += [t.strip() for t in tok.batch_decode(gen, skip_special_tokens=True)]
    return outs


@torch.no_grad()
def choice_logits(model, tok, prompts, token_ids, bs):
    """Raw next-token logits restricted to `token_ids`, one row per prompt."""
    dev = next(model.parameters()).device
    ids = torch.tensor(token_ids, device=dev)
    res = []
    for i in range(0, len(prompts), bs):
        enc = tok(prompts[i:i + bs], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        logits = model(**enc).logits[:, -1, :].float()
        res.append(logits[:, ids].cpu())
    return torch.cat(res)


def digit_ids(tok):
    return [tok.encode(str(d), add_special_tokens=False)[0] for d in range(1, 10)]
