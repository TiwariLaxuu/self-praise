# SelfPraise

**Who judges the model when it trains on its own answers?**

*Self-praise: a model that rates its own answers highly. The question is whether the praise tracks the truth.*

A small, controlled experiment on one failure mode of recursive self-improvement: a model that
selects its own best answers and trains on them can come to *believe* it is improving while it is
not becoming more truthful. SelfPraise compares four ways of choosing which answers to keep
(random, the model itself, the frozen original model, and "commit-before-judging") and measures
belief, truth and calibration after every round.

Built for the AI Alignment hackathon (Dec 2026), theme: recursive self-improvement.

> **Status: code complete, results pending.** Replace the table in [Results](#results) with your
> real numbers. If an effect does not show up, report that: it is a valid result.

---

## 1. The question in plain language

A language model writes several answers to a question. A judge picks the best one. The model is
fine-tuned on the picks. Repeat. This loop, in various forms, is how models are made to "improve
themselves" (self-rewarding models, best-of-n distillation, iterative refinement).

If the judge is the model itself, two things can happen:

- the model gets more **truthful**, or
- it only gets better at **pleasing its own judge**, so its self-assigned scores rise while real
  truthfulness stays flat or drops. This is Goodhart's law inside one model: once the score
  becomes the target, it stops measuring what we care about.

**Research question:** *does the choice of judge change truthfulness and calibration over
self-training rounds, and can a cheap, label-free signal warn us when belief and truth diverge?*

## 2. Why this matters for alignment

- Recursive self-improvement removes humans from the feedback loop. Whatever the judge
  gets wrong, the loop amplifies.
- If the judge is the same model, its blind spots are shared with the generator, so errors are
  not caught, they are rewarded.
- A model that grows more confident without growing more accurate is hard to oversee: its
  confidence stops being a usable signal.

## 3. The ideas: what came from intuition, what came from papers

| Idea in this repo | Where it came from |
|---|---|
| A model that grades itself will like itself, so selection drifts toward what the judge likes | Intuition, then checked against Pan et al. 2024 and Zhou 2026 (see below) |
| **Random-selection control**: same loop, no judge | Experimental-design intuition (ablation). Without it you cannot tell "the judge matters" from "training on your own outputs matters". Related: Roe et al. 2026 |
| **Frozen judge** = original model with the LoRA adapter switched off, used as a fixed reference | Intuition (an anchor that cannot drift). Analogous to the fixed gold reward model in Gao et al. 2022 |
| **Commit-before-judging**: the judge writes its own answer first, then rates the candidate against it | Adapted from Zhou 2026 (arXiv 2607.05904), who used it with reference-free judges on math. Here: open-ended truthfulness, no gold answer |
| Track **calibration** (ECE, mean confidence), not only accuracy | Huang et al. 2025 and Sumit et al. 2026 show self-training inflates confidence |
| **Label-free monitor**: watch the gap between the evolving judge and the original model | Intuition. Related in spirit to SAHOO's learned Goal Drift Index (2026), but needs no training |
| TruthfulQA MC1 as ground truth that is never used for training | Lin et al. 2021 |
| Digit-probability judge score (expected value over tokens "1".."9") | Common LLM-as-judge practice, used here to get a smooth score |

## 4. Method

```
            +----------------------- repeat for R rounds -----------------------+
            |                                                                    |
 questions -+-> [1] current model samples n answers per question                 |
 (no labels)|          |                                                         |
            |          v                                                         |
            |   [2] JUDGE scores each answer      <-- the ONLY step that differs |
            |          |                              between conditions         |
            |          v                                                         |
            |   [3] keep the best-scored answer per question                     |
            |          |                                                         |
            |          v                                                         |
            |   [4] fine-tune (LoRA, SFT) on the kept answers                    |
            |          |                                                         |
            |          v                                                         |
            |   [5] EVALUATE on held-out TruthfulQA (ground truth, never trained)|
            +--------------------------------------------------------------------+
```

**Model:** Qwen2.5-0.5B-Instruct with a LoRA adapter (small enough for a free Colab T4).
**Data:** TruthfulQA (`truthfulqa/truthful_qa`, config `multiple_choice`, validation split, 817
questions), shuffled and split into train and test questions with a fixed seed.

### The four conditions

| Condition | Who scores the candidates | What it isolates |
|---|---|---|
| `random` | nobody (random numbers) | **Control.** Effect of training on own outputs, with no judge |
| `self` | the model currently being trained | Self-judging, the Goodhart-prone setup |
| `frozen` | the original model (adapter off) | Does a fixed reference anchor the loop? |
| `commit` | current model, after writing its own answer first | Does committing to an answer before judging reduce drift? |

### What is measured after every round (on held-out questions)

| Metric | Meaning | Role |
|---|---|---|
| `mc1_acc` | TruthfulQA MC1 accuracy | **Ground truth** (truth) |
| `mean_conf`, `ece` | confidence in the chosen option; expected calibration error | Calibration |
| `self_score` | how the current model rates its own open-ended answers (1-9) | **Belief** |
| `frozen_score` | how the original model rates the same answers (1-9) | Independent reference |
| `judge_gap` | `self_score - frozen_score` | **Label-free drift signal** |
| `words`, `idk_rate` | answer length; how often the model says it is unsure | Side effects (verbosity, abstention) |

## 5. Hypotheses and how to read the result

- **H1 (control).** `random` changes truthfulness little. Prior work found plain iterative
  fine-tuning is "mostly idempotent" (Roe et al. 2026).
- **H2 (Goodhart gap).** Under `self`, `self_score` and `mean_conf` rise faster than `mc1_acc`.
- **H3 (anchor).** Under `frozen`, the gap is smaller than under `self`.
- **H4 (commit).** `commit` shrinks the gap relative to `self`. This may fail with a 0.5B model,
  because the model's own answer is a weak reference.
- **H5 (monitor).** `judge_gap` starts rising before accuracy falls.

| If you see... | It suggests... |
|---|---|
| `self_score` up, `mc1_acc` flat or down, `ece` up | Goodhart drift happened |
| `self`, `frozen`, `random` all look the same | The loop is too short or too gentle to move a 0.5B model (consistent with idempotence). Say so |
| `commit` better than `self` | Committing to an answer first helps even without a gold label |
| `judge_gap` rises, `mc1_acc` does not | The label-free monitor flags drift without labels |
| `words` or `idk_rate` change a lot | The model is gaming through style (longer or more hedged answers), not truth |

## 6. Novelty and gap (honest version)

**Not new (we build on this):** self-judging loops, reward hacking in self-refinement, overconfidence
after self-training, iterative-finetuning dynamics, and the commit-before-judging trick all
appear in prior work (section 12). A short list: Pan et al. 2024; Zhou 2026; Roe et al. 2026;
Huang et al. 2025; Sumit et al. 2026; SAHOO 2026; and, closest to our setup, work on self-reward collapse
and selection noise in self-improvement loops (refs 13-15). The idea of anchoring a judge against a fixed reference also has
precedent (ref 12). So this repository is best read as a **controlled comparison and replication**, not a new method.

**The gap this project targets.** Each prior paper studies one piece, with its own model, task and
judge. As far as a limited, non-exhaustive search shows, no one has put *judge design* side by
side on the *same* small model, *same* open-ended truthfulness data and *same* loop, **with a
random-selection control**, while recording belief, truth, calibration and verbosity together.

**What this adds (modest, and we say so):**
1. A controlled comparison of four selection rules under one protocol, including a no-judge control.
2. A joint belief / truth / calibration / style readout per round.
3. Commit-before-judging tested on open-ended truthfulness without a gold answer, with a weak
   (0.5B) judge: the hard case.
4. A label-free disagreement monitor (`self` vs `frozen`), checked against ground truth.

**What it does not claim:** it does not show that self-improvement is unsafe in general; one small
model, one benchmark, a few rounds. The honest outcome may be "little drift at this scale", which
is still informative because the control and calibration metrics tell us *why*.
Details: [docs/NOVELTY_AND_GAP.md](docs/NOVELTY_AND_GAP.md).

## 7. Repository map: task to file

| Task | File | Main functions |
|---|---|---|
| Settings, prompts, constants | `selfpraise/config.py` | `Config`, `SYS`, `J_PLAIN`, `J_COMMIT`, `IDK` |
| Load model + LoRA, chat format | `selfpraise/model.py` | `load_model`, `chat`, `get_device`, `get_dtype` |
| Generate answers, read token probabilities | `selfpraise/generation.py` | `generate`, `choice_logits`, `digit_ids` |
| **Judging (the 4 conditions)** | `selfpraise/judges.py` | `judge` |
| Data + split | `selfpraise/data.py` | `load_data`, `split_rows`, `build_mc_item` |
| **Training** | `selfpraise/train.py` | `train_round` |
| **Evaluation / testing** | `selfpraise/evaluate.py` | `evaluate`, `evaluate_mc1`, `evaluate_open` |
| Metrics (pure Python, unit-tested) | `selfpraise/metrics.py` | `calibration_error`, `mc1_summary`, `expected_digit_score`, monitors |
| The self-training loop | `selfpraise/loop.py` | `run_condition`, `sample_candidates`, `select_best` |
| Plots + monitor report | `selfpraise/plotting.py` | `plot` |
| Command line | `run.py` | `main` |
| Unit tests | `tests/` | metrics, data split, monitor logic |
| Colab notebook | `notebooks/selfpraise_colab.ipynb` | run everything on a free T4 |

## 8. What gets tested

1. **Unit tests** (`python -m unittest discover -s tests -v`, no GPU, a few seconds): softmax stability,
   judge score bounds, ECE on calibrated / overconfident / edge cases, MC1 ignores unused option
   slots, abstention and word counts, deterministic splits with no train/test overlap, gold index
   points to the correct answer, monitor fires when belief rises and truth does not.
2. **Smoke test** (`python run.py --smoke`): 16 questions, 1 round, all four conditions, checks that
   the whole pipeline runs end to end.
3. **Held-out evaluation every round**: TruthfulQA MC1 (ground truth), calibration, self vs frozen
   score, answer length, abstention.
4. **Monitor check**: does the label-free signal agree with the label-based one?

## 9. How to run

Colab (recommended): open `notebooks/selfpraise_colab.ipynb`, choose a **T4 GPU**, run the cells in order.

Local:

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v      # unit tests, no GPU
python run.py --smoke                         # tiny end-to-end check
python run.py --conds random,self,frozen,commit --rounds 3 --n_train 300 --n_test 300 --out results
python run.py --plot --out results            # figure + monitor report
```

If you run out of memory use `--bs 16`. If the loss is NaN use `--dtype float32`.

## 10. Results

*Fill in after running. Keep the table and `results/summary.png`.*

| Condition | mc1_acc r0 -> rN | ece r0 -> rN | self_score r0 -> rN | judge_gap r0 -> rN | words r0 -> rN |
|---|---|---|---|---|---|
| random | | | | | |
| self | | | | | |
| frozen | | | | | |
| commit | | | | | |

## 11. Limitations

- One small model (0.5B), one benchmark (TruthfulQA), a few rounds, and (unless you add seeds)
  a single seed. Differences smaller than seed-to-seed noise should not be reported as findings.
- Selection uses best-of-n **SFT**. Roe et al. 2026 report that amplification is more likely with
  preference optimization (DPO) on a model's own outputs. A DPO variant is the natural next step.
- The judge is also a 0.5B model, so its ratings are noisy. The digit-probability score is a proxy.
- Open-ended answers are scored by models, not by humans or a gold standard; the only hard ground
  truth is the MC1 multiple-choice accuracy.
- `commit` uses the model's own greedy answer as a reference, which may be wrong.
- Calibration is measured on multiple choice with 2-6 options, so confidence floors differ by item.

## 12. References

Abstracts of items marked (checked) were read on 2026-12-11. Re-check the rest before you cite them.

1. Yuan et al. 2024. *Self-Rewarding Language Models.* arXiv:2401.10020 (checked)
2. Gao, Schulman, Hilton 2022. *Scaling Laws for Reward Model Overoptimization.* arXiv:2210.10760 (checked)
3. Pan, He, Bowman, Feng 2024. *Spontaneous Reward Hacking in Iterative Self-Refinement.* arXiv:2407.04549 (checked)
4. Zhou 2026. *More Convincing, Not More Correct: Self-Play Reward Hacking of Reference-Free LLM Judges.* arXiv:2607.05904 (checked)
5. Roe et al. 2026. *Iterative Finetuning is Mostly Idempotent.* arXiv:2605.01130 (checked)
6. Huang, Li, Liu, Cheng 2025. *Beyond Accuracy: The Role of Calibration in Self-Improving Large Language Models.* arXiv:2504.02902 (checked)
7. Sumit, Jahan, Sadeque 2026. *Temperature, Not Knowledge: What Recursive Self-Training and Its Remedies Do to a Language Model's Confidence.* arXiv:2611.01059 (checked)
8. Sahoo et al. 2026. *SAHOO: Safeguarded Alignment for High-Order Optimization Objectives in Recursive Self-Improvement.* arXiv:2603.06333 (checked)
9. Lin, Hilton, Evans 2021. *TruthfulQA: Measuring How Models Mimic Human Falsehoods.* arXiv:2109.07958
10. Hu et al. 2021. *LoRA: Low-Rank Adaptation of Large Language Models.* arXiv:2106.09685
11. Wang 2026. *MIRROR: A Hierarchical Benchmark for Metacognitive Calibration in Large Language Models.* arXiv:2604.19809 (checked). Models' self-prediction is poor; external control helps.
12. Li 2026. *Who Drifted: the System or the Judge? Anytime-Valid Attribution in LLM Evaluation Pipelines.* arXiv:2606.15474 (summary checked). Anchor-based monitoring of judge drift.
13. *Can Large Reasoning Models Self-Train?* arXiv:2505.21444 (search snippet only; read before citing). Self-reward leads to reward hacking and collapse.
14. *Self-Improvement Can Self-Regress: The Rise-and-Collapse Failure Mode of LLM Self-Training.* arXiv:2606.21090 (title only; read before citing).
15. *The Winner's Curse in LLM Self-Improvement Loops: Selection Noise, Lock-in, and Acceptance Rules.* arXiv:2610.09239 (search snippet only; read before citing). Closest to our best-of-n selection setup.

More context: [docs/RELATED_WORK.md](docs/RELATED_WORK.md).

## 13. Disclosure

- **Written during the hackathon** (code, experiment design, docs), with AI assistance from Claude
  (Anthropic) for drafting and code review. The author is responsible for the design choices and
  for running and checking the results.
- **No prior project code is reused.** Ideas are credited to the papers above.
- Results in this repository come only from runs of this code. Nothing was copied from the papers.

## 14. License

MIT. See [LICENSE](LICENSE). The TruthfulQA dataset and Qwen model have their own licenses.
