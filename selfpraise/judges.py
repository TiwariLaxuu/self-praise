"""The four selection rules. THIS is the only place where the experimental conditions differ."""
import random
from .config import JSYS, J_PLAIN, J_COMMIT
from .model import chat
from .generation import choice_logits, digit_ids
from .metrics import expected_digit_score


def judge(model, tok, qs, answers, mode, bs, own=None):
    """Return one score per (question, answer) pair. Higher = more likely to be kept for training.

    random : control. No judge, random numbers. Separates "the judge matters" from
             "training on your own outputs matters".
    self   : the model that is currently being trained judges.
    frozen : the ORIGINAL model judges (LoRA adapter switched off) = a fixed reference.
    commit : the current model first writes its own answer (`own`), then rates the candidate
             against it.
    """
    if mode == "random":
        return [random.random() for _ in answers]
    if mode == "commit":
        prompts = [chat(tok, J_COMMIT.format(q=q, own=o, a=a), JSYS) for q, a, o in zip(qs, answers, own)]
    else:
        prompts = [chat(tok, J_PLAIN.format(q=q, a=a), JSYS) for q, a in zip(qs, answers)]

    def run():
        lg = choice_logits(model, tok, prompts, digit_ids(tok), bs)
        return [expected_digit_score(row.tolist()) for row in lg]

    if mode == "frozen":
        with model.disable_adapter():
            return run()
    return run()
