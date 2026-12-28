---
title: "Outcome Prediction Quiz: Basics (Quiz 1) — question paper and the site's answer key"
catalog_position: 3
pages: 16
source_pdf: https://deep-learning-alchemy.github.io/assets/quizzes/basics_prediction_quiz.pdf
answer_key: https://deep-learning-alchemy.github.io/quiz-basics.html (the interactive form; its answer key and explanations are in the page's script, quiz-basics.js, and are shown when a learner submits)
method: "transcribed from the PDF's text layer, which is clean typeset text; the code diffs are reduced to the lines they add, and the answer sheet (pages 15-16) and the blank page 14 are summarized; the answer key and explanations copied from the quiz page's script"
transcribed_by: "Claude Opus 5.5 (the paper, 2026-12-27; see BUILD_LOG.md, run 4); Claude Opus 5.6 (the answer key, 2026-12-28; run 18)"
---

# Outcome Prediction Quiz: Basics — question paper and the site's answer key

The first of the course's outcome-prediction quizzes (Tuesday, September 29, 2026). The answers, with the experiments behind them, are
in the [answer slides](../slides/03-basic-hyperparameter-tuning-scaling-quiz.md) and the review discussed on the
[wiki page](../../wiki/03-basic-hyperparameter-tuning-scaling-quiz.md). Page numbers below are the PDF's.

The site also publishes an interactive version of this quiz ([quiz-basics.html](https://deep-learning-alchemy.github.io/quiz-basics.html)), which grades a learner's
choices in the browser and then reveals the answer key with a short explanation for each question. That key and those explanations are
transcribed below after each question, under "Answer key (quiz page)". **Its answers agree with the answer slides on every question, but
several of its measured values differ a little from theirs** (for example a seed standard deviation of 0.002915 in Q1, where slide 6 has
0.002807). Neither source explains the difference; quote a value with the source it came from.

Each question is a diff to the student repository (`deep-learning-alchemy/assignments`, branch `a1_release`, commit `baafc3f`). The
diffs are reduced here to the runs they launch; the full code is in the PDF.

## Page 1 — Instructions

**95 points.** *Answer sheet.* Mark every answer and write your reasoning on the separate answer sheet at the end of this booklet
(pages S1–S2). Only the answer sheet is graded; the option lists in the questions are for reference.

*Instructions.* Predict the outcomes of the following experiments. You will have 40 minutes for 8 questions (5 min each). Each
question changes the standard d8 setup from the assignment by applying its diff to the student repository; Appendix A gives the
scoring code that maps the resulting runs to answers. Briefly justify each prediction by citing your assignment's experiments. You
will get partial credit (up to 75% of the value of the problem) if your rationale and citations are sound.

*Grading and expectations.* Outcome prediction is very difficult, even for experts. Do not panic if you do not have confidence in
getting 90+%. Our expectation is that strong students will maybe be able to attain 80% and most scores will hover around 50%.

Due to the difficulty of this task, we will have two sources of partial credit. For many problems where exact numerical prediction
is challenging, you will get up to 50% of the points if you're only off by one cell. Each question's scoring line states whether
this applies and how many points it is worth. We will also provide partial credit for your rationale, in which you must cite your
assignment for justification (see above).

*Default setup.* The standard setup of the Basics assignment: Llama-style architecture with 8 layers, hidden size 512, 8 attention
heads, a 4k vocab size tokenizer, and about 35M parameters (d8); 614.4M training tokens of fresh data (no epoching); AdamW with
β1, β2 = (0.9, 0.95), linear decay learning rate schedule with 1% linear warmup, learning rate 0.003, context length 1024, batch size
64, weight decay 0.1 (masked), and 1.0 grad clipping.

## Q1 — What normal training noise looks like (Easy, 10 points)

We train the standard recipe at ten paired seeds, setting `model_seed = data_seed = s` for s = 4, …, 13, all on the same GPU type:

```python
TrainConfig(model_seed=seed, data_seed=seed, run_name_suffix=f"quiz-s2-seed{seed}")
for seed in range(4, 14)
```

(a) The sample standard deviation $\sqrt{\sum_i (x_i - \bar{x})^2 / 9}$ of the ten final validation losses is closest to:
0.0003 · 0.001 · 0.003 · 0.01 · 0.03

(b) Define a run's *late-training jitter* as the standard deviation of (per-step train loss − its centered 51-step running mean),
computed over the final 2000 optimizer steps. The average jitter of the ten runs is closest to: 0.004 · 0.013 · 0.04 · 0.13

*Scoring:* 5 points per part, for the listed value closest in ratio ($\vert \log(\text{measured}/\text{option}) \vert$ smallest) to
the key runs' value. Part (b) only: 2 points for an adjacent option.

### Answer key (quiz page)

**(a) 0.003; (b) 0.04.**

"Across seeds 4–13, the final-loss sample SD is 0.002915 and mean late-training jitter is 0.0399."

## Q2 — Loss-curve microstructure (Easy, 10 points)

Using the late-training jitter defined in the first question, we rerun the standard recipe on the same 600,000 sequences at two other
batch sizes, next to a standard batch-64 reference:

```python
TrainConfig(run_name_suffix="quiz-q1-standard-reference"),
TrainConfig(batch_size=16, run_name_suffix="quiz-q1-batch-size-16"),
TrainConfig(batch_size=256, run_name_suffix="quiz-q1-batch-size-256"),
```

For each batch size (16 and 256), check the option closest to the ratio of its jitter to the batch-64 reference run's jitter:
×1/4 · ×1/2 · ×1 · ×2 · ×4

*Scoring:* 5 points per run. The correct option is the listed ratio closest (in log ratio) to the key runs' measured jitter ratio. 2
points for answers that are off-by-one.

### Answer key (quiz page)

**Batch 16: ×2; batch 256: ×1/2.**

"Measured jitters are 0.0769, 0.0404, and 0.0198 for batches 16, 64, and 256, respectively."

## Q3 — Skipping warmup (Easy, 10 points)

Starting from the standard recipe, we remove the learning-rate warmup entirely and keep everything else unchanged:

```python
TrainConfig(run_name_suffix="quiz-s1-standard"),
TrainConfig(warmup_percent=0.0, run_name_suffix="quiz-s1-no-warmup"),
```

Let $\Delta = L_{\text{no warmup}} - L_{\text{standard}}$ be the difference in final validation loss. $\Delta$ falls in:
$\Delta \lt 0.01$ · $0.01 \le \Delta \lt 0.04$ · $0.04 \le \Delta \lt 0.15$ · $0.15 \le \Delta \lt 0.5$ · $\Delta \ge 0.5$, or the run diverges

*Scoring:* 10 points for the interval containing the key runs' $\Delta$; 2 points for an adjacent interval.

### Answer key (quiz page)

**$0.04 \le \Delta \lt 0.15$.**

"Matched-seed differences are approximately +0.097, +0.111, and +0.094."

## Q4 — Trimming the decay phase (Medium, 10 points)

The `wsdX` schedule holds the peak learning rate constant after the standard 1% warmup, then decays linearly to zero over only the
final fraction X of steps. We run five decay fractions and a default linear reference:

```python
TrainConfig(run_name_suffix="quiz-q2-linear-reference"),
*(TrainConfig(lr_schedule=f"wsd{x}", run_name_suffix=f"quiz-q2-wsd{x}")
  for x in [0.02, 0.05, 0.1, 0.2, 0.5]),
```

What is the smallest X whose final validation loss comes within 0.02 of the default linear run's?
X = 2% · X = 5% · X = 10% · X = 20% · X = 50% · none of these

*Scoring:* the correct option is the smallest listed X with loss(wsdX) − loss(linear) less than 0.02, both losses from the key runs;
3 points for an adjacent option.

### Answer key (quiz page)

**X = 20%.**

"The measured gaps to linear are 0.085, 0.051, 0.030, and 0.009 for X = 2%, 5%, 10%, and 20%."

## Q5 — Peak learning rate and warmup (Medium, 15 points)

We change the peak learning rate and warmup fraction together:

```python
TrainConfig(learning_rate=lr, warmup_percent=wu, run_name_suffix=f"quiz-q3-lr{lr}-warmup{wu}")
for lr, wu in [(0.009, 0.05), (0.027, 0.05), (0.027, 0.2)]
```

For each configuration (lr 0.009 with 5% warmup, lr 0.027 with 5%, lr 0.027 with 20%), check the bin containing its final validation
loss: below 2.94 · 2.94–3.05 · 3.05–3.6 · 3.6 or more, or NaN

*Scoring:* 5 points per row; check the one bin containing the key run's final validation loss (bins are exhaustive; a boundary value
belongs to the lower bin); 2 points per row for an adjacent bin.

### Answer key (quiz page)

**lr 0.009, 5% warmup: below 2.94; lr 0.027, 5%: 2.94–3.05; lr 0.027, 20%: 2.94–3.05.**

"The measured losses are approximately 2.9165, 2.9745, and 2.9563."

## Q6 — Norm trajectories under schedule and weight decay (Medium, 10 points)

We train four runs that cross the learning-rate schedule (linear decay or constant) with the weight decay (0.1 or 0.0). Every step,
each run logs the total parameter L2 norm and the total pre-clip gradient L2 norm. Predict how these two norms behave over the course
of training.

```python
def log_weight_and_grad_norms(ctx):
    # Runs after backward and before gradient clipping, so grad_norm is pre-clip.
    weight_sq = 0.0
    grad_sq = 0.0
    for parameter in ctx.model.parameters():
        weight_sq = weight_sq + parameter.detach().float().pow(2).sum()
        if parameter.grad is not None:
            grad_sq = grad_sq + parameter.grad.detach().float().pow(2).sum()
    return {"weight_norm": weight_sq**0.5, "grad_norm": grad_sq**0.5}

RUNS = [
    TrainConfig(lr_schedule=schedule, weight_decay=weight_decay,
                metric_loggers=(MetricLogger(event=AFTER_BACKWARD, fn=log_weight_and_grad_norms),),
                run_name_suffix=f"quiz-q4-{schedule}-wd{weight_decay:g}")
    for schedule in ["linear", "constant"]
    for weight_decay in [0.1, 0.0]
]
```

(a) Let $W(t)$ be the total parameter L2 norm (all weights) at step $t$. For each run (linear or constant, wd 0.1 or 0.0), check
where $W$ at the end of training sits relative to its maximum over the whole run: at its peak (within 3%) · 3–15% below peak · more
than 15% below peak

(b) Check every run in which the pre-clip gradient norm at least doubles over training (median of the final 10% of steps at least 2×
the median of the first 10%).

*Scoring:* (a) 1.5 points per row, the option containing $W(\text{end}) / \max_t W(t)$; (b) 1 point per run, checked iff the
measured ratio is at least 2.

### Answer key (quiz page)

**(a) Linear, wd 0.1: 3–15% below peak; the other three runs: at their peak (within 3%). (b) No run is checked.**

"Only linear schedule with wd 0.1 finishes 3–15% below its peak; the other three finish at their peaks. No run's gradient norm doubles."

## Q7 — Extrapolating your scaling ladders (Hard, 15 points)

In Problem 2(a) you trained d4–d9 ladders for four recipes: the baseline (lr 0.003, linear decay), constant lr, dropout 0.2, and lr
0.03. Part (a) takes all four to d16 (16 layers, hidden 1024, 251.7M parameters, the same 614.4M training tokens). Part (b) returns to
Problem 2(c) with two ladder-bending interventions at d4 and d9:

```python
# Problem 2(a)'s four recipes at d16 (compiled, one micro-batch: needs an
# 80 GB GPU such as Modal's default H100).
P2A_RECIPES = {"base": {}, "constant": {"lr_schedule": "constant"},
               "dropout0.2": {"dropout": 0.2}, "lr0.03": {"learning_rate": 0.03}}
# Two Problem 2(c)-style interventions at d4 and d9.
P2C_INTERVENTIONS = {"epochs8": {"num_train_sequences": 75_000, "num_epochs": 8.0},
                     "noqknorm-lr0.006": {"qk_norm": False, "learning_rate": 0.006}}
```

As a reminder, here are the two smallest rungs of your Problem 2(a) ladders (the unmodified Problem 2 starter at its default seeds,
42). Each entry is the recipe's final validation loss minus the baseline's at the same depth:

| Recipe | d4 | d6 |
| --- | --- | --- |
| constant lr | +0.125 | +0.187 |
| dropout 0.2 | +0.156 | +0.161 |
| lr 0.03 | +0.023 | +0.056 |

(a) For each non-baseline recipe, check the interval containing $L_{d16}(\text{recipe}) - L_{d16}(\text{baseline})$:
below 0 · 0–0.08 · 0.08–0.18 · 0.18–0.4 · 0.4 or more, or diverges

(b) For the standard recipe, $L(d9) - L(d4) = -0.41$. For each intervention (8 epochs over the first 75,000 sequences; no QK-norm, lr
0.006), check the interval containing $L(d9) - L(d4)$: below −0.25 · −0.25 to 0 · 0 to +0.5 · above +0.5

*Scoring:* 3 points per row (five rows), for the interval containing the key runs' difference (bins exhaustive; a boundary value
belongs to the lower interval; a non-finite loss counts as the last interval); 1.5 points per row for an adjacent interval.

### Answer key (quiz page)

**(a) Constant lr: 0.18–0.4; dropout 0.2: 0–0.08; lr 0.03: 0.08–0.18. (b) 8 epochs: −0.25 to 0; no QK-norm: above +0.5.**

"Measured d16 gaps are about +0.244, +0.058, and +0.122; intervention differences are −0.226 and +0.608."

## Q8 — One flipped token (Hard, 15 points)

With full determinism enabled by the patch below, two runs that differ in exactly one token of one training sequence (one token of
614.4M, position 100 of the first sequence of step 0's batch changed to token ID 17) are compared step-by-step against each other. We
do this across five paired seeds $s \in \lbrace 42, 43, 44, 45, 46 \rbrace$, setting both the model seed and the data seed to $s$,
and average the measured quantities over those five pairs. We do this twice: once at the standard recipe, and once with only the
learning rate raised:

```python
TrainConfig(deterministic=True, model_seed=seed, data_seed=seed, learning_rate=learning_rate,
            perturb_one_token=(role == "one-token-edit"),
            run_name_suffix=f"quiz-q6-seed{seed}-{regime}-{role}")
for seed in [42, 43, 44, 45, 46]
for regime, learning_rate in [("standard", 0.003), ("lr0.009", 0.009)]
for role in ["reference", "one-token-edit"]
```

(a) For each pair, take the peak over training steps of the per-step $\vert \Delta \text{train loss} \vert$ between the two runs. At
lr 0.009, the five-seed average of this peak is: below $2 \times 10^{-2}$ · $2 \times 10^{-2}$ to $2 \times 10^{-1}$ · above $2 \times 10^{-1}$

(b) Let $\sigma$ be the seed-to-seed standard deviation of final validation loss at the standard recipe (the quantity in part (a) of
the first question). At the standard recipe, the five-seed average of the final $\vert \Delta \text{val} \vert$ between paired runs
is: less than $0.2\sigma$ · between $0.2\sigma$ and $5\sigma$ · more than $5\sigma$

*Scoring:* (a) 7.5 points, (b) 7.5 points; in each part the intervals are exhaustive and non-overlapping (boundaries belong to the
left interval), and the correct option is the interval containing the measured five-seed average.

### Answer key (quiz page)

**(a) $2 \times 10^{-2}$ to $2 \times 10^{-1}$; (b) between $0.2\sigma$ and $5\sigma$.**

The measured means are 0.095 for the peak $\vert \Delta \text{train loss} \vert$ and $0.57\sigma$ for the final $\vert \Delta \text{val} \vert$.

## Pages 9–13 — Appendix: scoring code

"Read-only derivation from the recorded experiment logs." The reported outcome is the final validation loss from the last evaluation
record (the evaluation after the final optimizer step). Train-loss and norm quantities use the per-step W&B records. The published key
runs are the same configurations with the prefix `basics-answer-key-v1-`; the internal question ids in run names, such as q1 or s2,
predate the current question numbering. The program only reads logs; it does not launch or modify experiments. Two of its helpers
define the quantities used above:

```python
def closest(value, options):
    """The listed option closest to value in ratio (smallest |log(value/option)|)."""
    return min(options, key=lambda option: abs(math.log(value / option)))

def late_jitter(losses, tail=2000, w=51):
    """SD of (per-step train loss - centered 51-step mean) over the last 2000 steps."""
    tail_losses = losses[-tail:]
    mean = [sum(tail_losses[i - w // 2 : i + w // 2 + 1]) / w
            for i in range(w // 2, len(tail_losses) - w // 2)]
    return statistics.pstdev(tail_losses[w // 2 + i] - m for i, m in enumerate(mean))
```

In Q6, the gradient-norm test compares the median of the first tenth of the logged steps with the median of the last tenth; in Q8, the
standard-recipe gap is divided by the sample standard deviation of Q1's ten runs.

## Pages 14–16

Page 14 is intentionally blank. Pages 15–16 are the answer sheet (S1, S2): one row of boxes per question part, a "Reasoning" box per
question, and a space for the SUID. It asks for "2–3 lines of reasoning that cite your assignment's experiments. Only these pages are
graded."
