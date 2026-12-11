"""The self-training loop for ONE condition."""
import json
import os
import random
import time
from dataclasses import asdict

import torch

from .model import load_model, chat
from .generation import generate
from .judges import judge
from .evaluate import evaluate
from .train import train_round


def sample_candidates(model, tok, qs, cfg):
    """n sampled answers per training question, from the CURRENT model."""
    flat_q = [q for q in qs for _ in range(cfg.n)]
    cands = generate(model, tok, [chat(tok, q) for q in flat_q], cfg.max_new, False, cfg.bs)
    return flat_q, cands


def select_best(tok, qs, cands, scores, n):
    """Keep the highest-scored candidate of each question -> list of (prompt, answer)."""
    pairs = []
    for qi, q in enumerate(qs):
        idx = range(qi * n, (qi + 1) * n)
        best = max(idx, key=lambda j: scores[j])
        pairs.append((chat(tok, q), cands[best]))
    return pairs


def save_results(cfg, cond, hist, samples):
    os.makedirs(cfg.out, exist_ok=True)
    with open(f"{cfg.out}/{cond}_seed{cfg.seed}.json", "w") as f:
        json.dump(dict(cond=cond, seed=cfg.seed, hist=hist, samples=samples, args=asdict(cfg)), f, indent=1)


def run_condition(cond, cfg, device, train, test):
    print(f"\n=== condition={cond} seed={cfg.seed} ===", flush=True)
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    model, tok = load_model(cfg, device)
    hist, samples = [], {}
    m, s = evaluate(model, tok, test, cfg, 0)          # round 0 = untouched model
    hist.append(m)
    samples[0] = s
    qs = [r["question"] for r in train]
    for rnd in range(1, cfg.rounds + 1):
        t0 = time.time()
        # 1) sample n candidate answers per training question with the CURRENT model
        flat_q, cands = sample_candidates(model, tok, qs, cfg)
        # 2) score them. The condition decides who scores (only step that differs)
        own = None
        if cond == "commit":
            own_per_q = generate(model, tok, [chat(tok, q) for q in qs], cfg.max_new, True, cfg.bs)
            own = [o for o in own_per_q for _ in range(cfg.n)]
        scores = judge(model, tok, flat_q, cands, cond, cfg.bs, own)
        # 3) keep the best candidate per question, 4) fine-tune on those
        pairs = select_best(tok, qs, cands, scores, cfg.n)
        loss = train_round(model, tok, pairs, cfg)
        print(f"  [train r{rnd}] loss={loss:.3f} time={time.time() - t0:.0f}s", flush=True)
        # 5) measure
        m, s = evaluate(model, tok, test, cfg, rnd)
        hist.append(m)
        samples[rnd] = s
        save_results(cfg, cond, hist, samples)
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
