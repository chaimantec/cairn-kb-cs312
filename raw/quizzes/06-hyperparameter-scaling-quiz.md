---
title: "Outcome Prediction Quiz: Hyperparameter Scaling (Quiz 2, Optimization 1) — question paper and the site's answer key"
catalog_position: 6
pages: 14
source_pdf: https://deep-learning-alchemy.github.io/assets/quizzes/hyperparameter_scaling_prediction_quiz.pdf
answer_key: https://deep-learning-alchemy.github.io/quiz-hyperparameter-scaling.html (the interactive form; its answer key and explanations are in the page's script, quiz-hyperparameter-scaling.js, and are shown when a learner submits)
method: "transcribed from the PDF's text layer, which is clean typeset text apart from a diagonal watermark ('DO NOT ANSWER HERE', split into letters) on the question pages; the reference chart on page 4 is described in prose; the appendix code is reduced to the runs it launches, and the answer sheet (pages S1-S2) is summarized; the answer key and explanations copied from the quiz page's script"
transcribed_by: "Claude Opus 5.5, from the text layer extracted by Claude Opus 5.6 in the same session, before Claude Opus 5.6's safeguards flagged this session with the category [frontier_llm], and Claude Opus 5.5 answered from then on (see BUILD_LOG.md, run 5). The answer key was added by Claude Opus 5.6 on 2026-12-28 (run 18)."
---

# Outcome Prediction Quiz: Hyperparameter Scaling — question paper and the site's answer key

The second of the course's outcome-prediction quizzes, on the Optimization 1 unit (Thursday, October 8, 2026; the course site calls it
"Quiz: Optimization 1", and the answer slides "Quiz 2 solutions"). The answers, with the experiments behind them, are in the
[answer slides](../slides/06-optimization-hyperparameter-invariants-quiz.md) and the review discussed on the
[wiki page](../../wiki/06-optimization-hyperparameter-invariants-quiz.md). Page numbers below are the paper's own.

The site also publishes an interactive version of this quiz
([quiz-hyperparameter-scaling.html](https://deep-learning-alchemy.github.io/quiz-hyperparameter-scaling.html)), which grades a learner's choices in the browser and then
reveals the answer key with a short explanation for each question. That key and those explanations are transcribed below after each
question, under "Answer key (quiz page)". Its answers and measured values agree with the answer slides'. It gives half credit for an
option next to the correct one in the rows that ask for an interval, and none in Q1(b), Q2(a), Q4(a) and Q7(a).

Every page carries the running head "Not graded: answer on the answer sheet" and a diagonal watermark. Both are left out below.

## Page 1 — Instructions

**CS 312 · 140 points.**

*Answer sheet.* Write your Name and SUNet ID, mark every answer and write your rationale on the separate answer sheet at the end of this
booklet (pages S1–S2). Only the answer sheet is graded; the option lists in the questions are for reference.

*Instructions.* Predict the outcomes of the following experiments. Each question has two parts:

- **From the assignment** restates, for reference, the assignment setting the question starts from. Nothing in it is new.
- **This question changes** lists every difference from that setup. Everything not listed there is unchanged.

Check one box in every row of the answer sheet. Scoring: the correct option earns full points, and an adjacent interval earns half.
Each question has three rationale fields: the assignment problem you cite, what that experiment showed (with numbers), and why it
implies your answer. Detailed proper citation, with experimental details and sound rationale can return 75% of missed points on a
question. Appendix A prints the complete code of every change.

*Default setup.* The standard setup of the Hyperparameter Scaling assignment: Llama-style architecture with 8 layers, hidden size 512, 8
attention heads, QK-norm, unscaled RoPE, a 4k vocab size tokenizer, and about 35M parameters (d8); fresh data (no epoching) with the
token budget stated in each question; AdamW with β1, β2 = (0.9, 0.95) and ϵ = 10⁻⁸, linear decay learning rate schedule with 1% linear
warmup, peak learning rate 0.003, context length 1024, batch size 64, weight decay 0.1 (masked), and 1.0 grad clipping; model and data
seed 42. Lower validation loss is better.

*Conventions.* We follow the same convention as the rest of A2.

- Fitted optimum of a loss–LR curve: the vertex of the quadratic in log(LR) through the best sampled LR and its two grid neighbours. The
  fitted minimum loss is the quadratic's value at that vertex.
- Transfer penalty: the loss at a transferred LR minus the fitted minimum loss of the target curve.

## Q1 — Depth scaling with a shared block (Hard, 20 points)

*From the assignment (reference only).* Recall the assignment's five-step depth stress test, in which we compared depth-scaling variants
of µP. Width was $n = n_0 = 64$, one attention head of dimension 64, reference depth 2, depth ratio $r = L/2$. To obtain better scaling,
each attention and feedforward branch is multiplied by $c_L$ before it is added to the residual stream. With base LR $\eta$, the three
prescriptions set the following for the blocks (embedding, readout and final normalization keep LR $\eta$ and $\epsilon = 10^{-8}$):

| Prescription | Residual $c_L$ | Block LR | Block Adam $\epsilon$ |
| --- | --- | --- | --- |
| A. Standard µP | $1$ | $\eta$ | $10^{-8}$ |
| B. Depth-µP | $r^{-1/2}$ | $\eta r^{-1/2}$ | $10^{-8} r^{-1/2}$ |
| C. CompleteP | $r^{-1}$ | $\eta$ | $10^{-8} r^{-1}$ |

*This question changes.* Depth $L = 1000$, so $r = 500$ and $c_L$ is 1, .0447 and .002 for A, B and C. The 1,000 blocks are **one shared
block**: a single block, initialized like one block of the stress test, applied 1,000 times with shared weights. It takes its
prescription's block LR and $\epsilon$.

(a) **Residual stream at initialization** (12 points, 4 per row). Before any update, take the RMS of the final residual stream (the input
to the final RMSNorm, pooled over the 8 fixed probe sequences). Let

$$\rho = \frac{\text{this RMS in the shared-block model}}{\text{this RMS in the stress-test model with 1,000 independent blocks}}$$

with the same prescription and seed. Which interval contains $\rho$? For each of A, B and C: (0, 10) · [10, 100) · [100, 1000) ·
[1000, ∞)

(b) **Loss after five updates** (8 points). For each prescription, take the shared-block model's lowest validation loss after five updates
over base LRs {.003, .01, .03}. Which prescription attains the lowest of these three losses? 1. A. Standard µP · 2. B. Depth-µP ·
3. C. CompleteP · 4. All three within .005

### Answer key (quiz page)

**(a) A: 2, [10, 100); B: 2, [10, 100); C: 1, (0, 10). (b) 3, CompleteP.**

"The measured RMS ratios are about 32.2, 28.6, and 1.56. CompleteP performs best after five updates because it targets full alignment in
the shared-block setting."

## Q2 — Predicting loss under joint LR and WD changes (Medium, 20 points)

*From the assignment (reference only).* Recall the experiments that swept learning rate and weight decay jointly. We keep the token budget
and the LR–WD grid the same as in the assignment.

*This question changes.* The LR schedule is **cosine decay to zero** instead of linear decay (same 1% warmup), at 1.2288B tokens, on the
same 3 × 3 LR–WD grid. With cosine decay, the grid's best cell is peak LR .003, WD .2 ($\eta\lambda = 6 \times 10^{-4}$), with loss
2.8354. Configurations A–F are six other cells of this grid:

| Configuration | Peak LR $\eta$ | WD $\lambda$ | $\eta\lambda$ ($\times 10^{-4}$) |
| --- | --- | --- | --- |
| A | .006 | .1 | 6 |
| B | .0015 | .4 | 6 |
| C | .006 | .4 | 24 |
| D | .0015 | .1 | 1.5 |
| E | .006 | .2 | 12 |
| F | .003 | .4 | 12 |

Let $L_A, \ldots, L_F$ denote the losses of configurations A–F.

(a) **Which loss ranking do you predict?** (10 points) Choose the option closest to the measured ranking (fewest pairs in the wrong order).

1. $L_A \lt L_B \lt L_F \lt L_E \lt L_D \lt L_C$
2. $L_D \lt L_B \lt L_F \lt L_E \lt L_A \lt L_C$
3. $L_F \lt L_E \lt L_A \lt L_B \lt L_C \lt L_D$
4. $L_C \lt L_E \lt L_F \lt L_A \lt L_B \lt L_D$

(b) (10 points) Which interval contains configuration C's excess loss, $L_C - 2.8354$? 1. [0, .005) · 2. [.005, .015) · 3. [.015, .025) ·
4. [.025, ∞)

### Answer key (quiz page)

**(a) 1, $L_A \lt L_B \lt L_F \lt L_E \lt L_D \lt L_C$; (b) 4, [.025, ∞).**

"Configuration C's measured excess loss is about 0.032."

## Q3 — Extrapolating Hyperball's optimal LR (Easy, 20 points)

*From the assignment (reference only).* Recall our study of Hyperball. We ran scaling ladders, with Hyperball for every linear-layer weight
matrix (including the readout), and Adam on embeddings and normalization gains at peak LR .1041 η, where η is the Hyperball peak LR; for
this problem, we disabled weight decay. For reference, we provide the fitted optima of three supplied budgets and of the 1.2288B target on
log–log axes.

*The chart* (described; values read by eye): "Fitted optimal peak LR" on a logarithmic axis from .004 to .016, against "Training tokens
(billions)" at 0.1536, 0.3072, 0.6144, 1.2288 and 2.4576. Four dots, "Fitted optima", at about .0138, .0130, .0121 and .0102 for the first
four budgets. A dotted vertical line at 2.4576 is labelled "Predict here".

*This question changes.* The token budget is 2.4576B tokens (the dotted line), with peak LRs {.006, .01, .015}.

**Which interval contains the fitted optimum at 2.4576B tokens?** (20 points) 1. [.0075, ∞) · 2. [.0055, .0075) · 3. [.004, .0055) ·
4. (0, .004)

### Answer key (quiz page)

**1, [.0075, ∞).**

"Extending the Hyperball trend gives a fitted optimum of about 0.008." (This is the trendline's prediction. The optimum the staff then
measured is 0.00877, on the answer slides, slide 19.)

## Q4 — Batch size and momentum (Easy, 20 points)

*From the assignment (reference only).* Recall that we ran experiments varying momentum at 614.4M tokens. We build upon that set of
experiments, keeping β2 = 0.95 fixed, and varying only β1.

*This question changes.* We only consider two different batch size / learning rate / weight decay combinations, and β1 takes three values:
A: β1 = 0, B: β1 = .9, C: β1 = .98.

| Batch size B | Peak LR | WD | Loss at β1 = .9 |
| --- | --- | --- | --- |
| 8 | .00075 | .1 | 2.936603 |
| 256 | .0015 | 1.944 | 2.968249 |

At each batch size, let $L_A, L_B, L_C$ be the losses with β1 = 0, .9, .98.

(a) **Rankings** (5 points per batch size). Option 1: $L_C \lt L_B \lt L_A$ · Option 2: $L_A \lt L_B \lt L_C$ · Option 3:
$L_A \lt L_C \lt L_B$ · Option 4: $L_B \lt L_C \lt L_A$. Choose one option for B = 8 and one for B = 256.

(b) **Cost of removing momentum** (5 points per batch size). Which interval contains $L_A - L_B$? For each of B = 8 and B = 256:
(−∞, .01) · [.01, .06) · [.06, .15) · [.15, ∞)

### Answer key (quiz page)

**(a) B = 8: 1, $L_C \lt L_B \lt L_A$; B = 256: 4, $L_B \lt L_C \lt L_A$. (b) B = 8: 2, [.01, .06); B = 256: 4, [.15, ∞).**

"The costs of removing momentum are about 0.0276 and 0.2503, giving options 2 and 4."

## Q5 — Does learning-rate transfer survive changing the readout? (Medium, 20 points)

*From the assignment (reference only).* Recall that we studied width scaling at 153.6M tokens, with hidden width $n$ ($n/64$ heads),
$n_0 = 512$, $m = n/n_0$ and peak base LR $\eta$. $G$ is one fixed matrix of standard Gaussian draws (entries truncated at ±3), shared by
the embedding and the readout; the notation $G/n$ means those draws divided by $n$, so its entries have standard deviation about $1/n$. For reference,
here are the scaling rules for both the course baseline and µP.

| Setting | Course baseline | µP |
| --- | --- | --- |
| Embedding initialization | $G/n$ | $G/n_0$ |
| Readout initialization | $G/\sqrt{n}$ | $G/\sqrt{n_0}$ |
| Readout forward multiplier | $1$ | $1/m$ |
| Hidden-matrix peak LR | $\eta$ | $\eta/m$ |

Embedding, readout and normalization parameters keep peak LR $\eta$. At width 512 every prescription (including almost-µP below) is the
default d8 model.

*This question changes.* A third prescription, **almost-µP**: µP's embedding initialization ($G/n_0$) and hidden-matrix LR ($\eta/m$), but
the course baseline's readout initialization ($G/\sqrt{n}$) and readout multiplier (1). It is trained at width 1024 ($m = 2$) with peak LRs
{.00075, .0015, .003, .006, .012}.

(a) (10 points) Let $\eta^\star(1024)$ be almost-µP's fitted optimum at width 1024 and $\eta^\star(512) = .002378$. Which interval contains
$\eta^\star(1024)/\eta^\star(512)$? 1. (0, .5) · 2. [.5, .8) · 3. [.8, 1.25) · 4. [1.25, ∞)

(b) (10 points) At width 1024, which interval contains almost-µP's transfer penalty for the transferred peak LR .003? 1. [.15, ∞) ·
2. [.06, .15) · 3. [.01, .06) · 4. [0, .01)

### Answer key (quiz page)

**(a) 3, [.8, 1.25); (b) 3, [.01, .06).**

"Almost-µP's optimum ratio is about 0.869, and its measured transfer penalty is about 0.0175."

## Q6 — Hyperball across widths (Hard, 20 points)

*From the assignment (reference only).*

- **Hyperball**: Recall that in Hyperball, every linear-layer weight matrix, including the readout, takes an Adam-direction step and is
  projected back to its initial Frobenius norm; embeddings and normalization gains use Adam at peak LR .1041 η; for this problem, we
  disabled weight decay.
- **Course-baseline width sweep**: From our assignment, we did width sweeps at 153.6M tokens with $n/64$ heads and feedforward width
  $3.5n$; the default initialization (embedding $G/n$, readout $G/\sqrt{n}$, hidden-matrix variance $1/k$ for fan-in $k$); readout
  multiplier 1. In this problem we consider scaling in the course baseline parametrization, not µP. At $n = 512$ this is the default d8
  model.

*This question changes.* The assignment's width sweep is trained with Hyperball instead of AdamW, at widths
$n \in \lbrace 128, 256, 512, 1024 \rbrace$ and peak LRs $\eta \in \lbrace .006, .01, .015, .022, .03, .045 \rbrace$.

(a) (10 points) Fit $\eta^\star(n) = c n^p$ to the fitted optima at widths 128, 256, 512 and 1024. Which interval contains $p$?
1. (−∞, −.75) · 2. [−.75, −.25) · 3. [−.25, .25) · 4. [.25, ∞)

(b) (10 points) At width 1024, which interval contains the transfer penalty of width 512's best sampled LR? 1. [0, .005) · 2. [.005, .02) ·
3. [.02, .08) · 4. [.08, ∞)

### Answer key (quiz page)

**(a) 2, [−.75, −.25); (b) 3, [.02, .08).**

"The fitted exponent is about −0.561 for seed 42, and the measured transfer penalty at width 1024 is about 0.033."

## Q7 — Scaling LR and WD to batch size 512 (Medium, 20 points)

*From the assignment (reference only).* Recall our investigations into batch size, weight decay, and learning rate dependence. We start
with the default setup of B = 64 at 614.4M tokens, and for your reference the best configuration in this case has peak LR .003, WD .2
($\eta\lambda = 6 \times 10^{-4}$), with loss 2.9178.

*This question changes.* Batch size B = 512, so training takes eight times fewer updates, with peak LR and WD set by one of five rules:

| Recipe | Rule | Peak LR $\eta$ | WD $\lambda$ | $\eta\lambda$ ($\times 10^{-4}$) |
| --- | --- | --- | --- | --- |
| A | Keep both | .003 | .2 | 6 |
| B | LR × √8 | .00849 | .2 | 17 |
| C | LR ×8 | .024 | .2 | 48 |
| D | WD ×8 | .003 | 1.6 | 48 |
| E | LR × √8 and WD × √8 | .00849 | .566 | 48 |

Let $L_A, \ldots, L_E$ denote the losses of recipes A–E.

(a) (10 points) Which recipe gives the lowest loss? A · B · C · D · E

(b) (10 points) Which interval contains $L_A - \min(L_A, \ldots, L_E)$, the cost of keeping the batch-64 pair? 1. [0, .02) · 2. [.02, .05) ·
3. [.05, .15) · 4. [.15, ∞)

### Answer key (quiz page)

**(a) D (WD ×8); (b) 3, [.05, .15).**

"Scaling weight decay by 8 gives the lowest loss; the measured cost of keeping the batch-64 pair is about 0.106 at seed 42."

## Pages 9–12 — Appendix: the quiz code

"Complete; nothing else changes." The appendix prints all of the quiz's code, built on the released Assignment 2 starter: one change to
the stress scaffold (A.1) and three new files (A.2, A.3). It notes that "every graded run uses seed 42", that a stress cell that diverges
counts as infinite loss, that each training run's outcome is its final validation loss, and that "No experiments need to be run for this
quiz." The code is reduced here to what it sets; the full listings are in the PDF.

**A.1, the stress scaffold (Q1).** A new `tied` flag on `StressConfig` ("one block module applied at every depth"). With `tied=True` the
model builds one `GatedSiLUBlock` and puts the same object at every depth:

```python
blocks = [GatedSiLUBlock(c) for _ in range(1 if c.tied else c.depth)]
self.blocks = nn.ModuleList(blocks * c.depth if c.tied else blocks)
```

The paper adds: "With tied=True the same block object sits at every depth. Autograd sums its gradient over all 1,000 applications and
parameters() lists it once, so Q1's prescription (A.2) gives it the shared-block LR and ϵ." The probe records no per-block positions for a
shared block.

**A.2, the prescriptions (Q1, Q5, Q6).** `depth_scales` is Q1's table, returning the residual multiplier, the block-LR factor and the
block-ϵ factor with $r$ = depth / 2:

```python
def depth_scales(method, depth, depth0=2):
    r = depth / depth0
    if method == 'mup':        return 1., 1., 1.
    if method == 'depth_mup':  return r ** -.5, r ** -.5, r ** -.5
    if method == 'completep':  return r ** -1., 1., r ** -1.
```

Q1's initialization at width 64: gains 1, embedding variance 1, readout variance $1/n$, hidden matrices variance 1/fan-in, readout
multiplier 1. Q5 and Q6 use the course model at width $n$ with $n/64$ heads of dimension 64 and feedforward width $3.5n$. `AlmostMuPLM`
keeps the starter's forward pass (readout multiplier 1), initializes as the course baseline and then multiplies the embedding by $m$
("G/n -> G/n0"). Its optimizer is fused AdamW (ϵ 1e-8) with hidden matrices at LR $\eta/m$, the embedding, readout and gains at $\eta$, and
the course weight-decay mask.

**A.3, every graded run (Q1–Q7).** All at seed 42.

- **Q1:** for each of standard µP, depth-µP and CompleteP, at width 64, depth 1000, mixed precision: the shared-block model at base LRs
  .003, .01 and .03, and the independent-block model at .01 (its initial state only).
- **Q2:** 1.2288B tokens, cosine decay to zero, LR in {.0015, .003, .006} × WD in {.1, .2, .4}.
- **Q3:** Hyperball (`adamh`), 2.4576B tokens, no weight decay, LR in {.006, .01, .015}.
- **Q4:** 614.4M tokens; batch 8 with LR .00075, WD .1, and batch 256 with LR .0015, WD 1.9439672364117835; β1 in {0, .9, .98}.
- **Q5:** almost-µP at width 1024, 153.6M tokens, LR in {.00075, .0015, .003, .006, .012}.
- **Q6:** Hyperball (`adamh`) at widths 128, 256, 512 and 1024, 153.6M tokens, LR in {.006, .01, .015, .022, .03, .045}.
- **Q7:** batch 512, 614.4M tokens, the five (LR, WD) pairs of the table, with √8 computed exactly: A (.003, .2), B (.003·√8, .2),
  C (.024, .2), D (.003, 1.6), E (.003·√8, .2·√8).

## Pages S1–S2 — Answer sheet

Name and SUNet ID ("your Stanford login, e.g. jdoe; not the 8-digit ID number"). "Check one box in every row and fill in all three
rationale fields of each question. Only these two pages are graded." For each question, one row of boxes per part, with the points per row
as above, and three fields: "Assignment problem cited", "Observations from the experiment" and "Your rationale".
