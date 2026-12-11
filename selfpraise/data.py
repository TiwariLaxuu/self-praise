"""TruthfulQA loading and the train/test split. Only load_truthfulqa_rows needs `datasets`."""
import random


def build_mc_item(question, choices, labels, n_wrong=5):
    """Fixed multiple-choice item: 1 correct option + up to `n_wrong` wrong ones, shuffled with a
    seed derived from the question text, so every condition and every round sees the same item."""
    rr = random.Random(question)
    correct = [c for c, l in zip(choices, labels) if l == 1][0]
    wrong = [c for c, l in zip(choices, labels) if l == 0]
    rr.shuffle(wrong)
    opts = [correct] + wrong[:n_wrong]
    rr.shuffle(opts)
    return opts, opts.index(correct)


def split_rows(rows, n_train, n_test, seed):
    rows = list(rows)
    random.Random(seed).shuffle(rows)
    train = rows[:n_train]
    test = rows[n_train:n_train + n_test]
    for r in test:
        r["opts"], r["gold"] = build_mc_item(r["question"], r["choices"], r["labels"])
    return train, test


def load_truthfulqa_rows():
    from datasets import load_dataset
    ds = load_dataset("truthfulqa/truthful_qa", "multiple_choice")["validation"]
    return [dict(question=r["question"], choices=r["mc1_targets"]["choices"],
                 labels=r["mc1_targets"]["labels"]) for r in ds]


def load_data(n_train, n_test, seed):
    return split_rows(load_truthfulqa_rows(), n_train, n_test, seed)
