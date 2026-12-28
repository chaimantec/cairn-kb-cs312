---
title: "Outcome Prediction Quiz: Generalization (Quiz 6) — question paper and the site's answer key"
catalog_position: 17
pages: "question paper 14 (instructions 1, questions 2-8, appendix 9-10, answer sheet S1-S4)"
source_pdf: https://deep-learning-alchemy.github.io/assets/quizzes/generalization_prediction_quiz.pdf
answer_key: https://deep-learning-alchemy.github.io/quiz-generalization.html (the interactive form; its answer key and explanations are in the page's script, quiz-generalization.js, and are shown when a learner submits)
method: "transcribed from the paper's text layer, which is clean typeset text; equations and tables reconstructed from the layout; the two figures described from the copies on the answer slides; the appendix diffs reduced to what they do; the answer key, half-credit options, explanations and measured values copied from the quiz page's script"
transcribed_by: "Claude Opus 5.6"
---

# Outcome Prediction Quiz: Generalization — question paper and the site's answer key

The sixth of the course's outcome-prediction quizzes, on the generalization unit (Thursday, November 19, 2026). The course site's schedule calls it
"Quiz: Generalization", the paper and the quiz page "Outcome Prediction Quiz: Generalization", the answer slides "Quiz 6 - Generalization" and the
video's title "Quiz 6 Review". The review is on the [wiki page](../../wiki/17-dropout-learning-rate-schedules-ema-quiz.md), and the answer slides are in
[the slide file](../slides/17-dropout-learning-rate-schedules-ema-quiz.md).

The site publishes no typeset solutions for this quiz. It does publish an interactive version of it
([quiz-generalization.html](https://deep-learning-alchemy.github.io/quiz-generalization.html)), which grades a learner's choices in the browser and then
reveals the answer key with a short explanation for each question. That key and those explanations are transcribed below after each question, under
"Answer key (quiz page)".

Every page carries the running heads "Outcome Prediction Quiz: Generalization" and "40 minutes"; they are left out below.

## Page 1 — Instructions

**CS 312 · 40 minutes · 100 points**

*How to answer.* Seven questions, 100 points. Use your Assignment 6 experiments to predict the outcomes. Submit only answer pages S1–S4, printed
double-sided on two sheets. For Q1–Q6, assignment evidence and reasoning can recover up to 75% of missed points. Q7 does not allow rationales. Candidate
plots show possible outcomes. Lower validation loss is better.

*Reference recipe.* Use the A6 DNA setting: 30,000 training sequences of length 1,024 (about 30M tokens), with the same 1,000 validation sequences. One
epoch is one pass over this fixed pool. Default: dense d8, 32 epochs, peak LR 0.003, WD 3.2. AdamW, batch 64, microbatch 8, 75 warmup updates, then
linear decay to zero. No dropout or stochastic depth. d8 has eight blocks, width 512, MLP width 1,792, and vocabulary 19.

Unless stated otherwise, keep these defaults and compare terminal validation NLL. Ensembles average prediction probabilities, with dropout disabled at
evaluation. Exact protocols are in Appendix A.

(LR is the learning rate, WD the weight decay, and NLL the negative log-likelihood, that is, the loss.)

## Q1 — Architecture (Easy, 12 points)

Code changes: Appendix A.1, page 9.

**(a) MoE expert count** (6 points). *TLDR: Expert-count scaling at fixed hyperparameters.*

Use the assignment's top-1, quantile-balanced MoE at the default recipe. Vary experts per MLP over $\lbrace 1, 2, 3, 4, 6, 8 \rbrace$, holding expert
width and hyperparameters fixed; one expert is dense d8. Which plot matches mean terminal validation loss over five matched seeds?

*The figure* (described). Four panels with a dashed line at the one-expert loss, about 1.262. In A the loss falls to about 1.257 at six experts; in B it
rises throughout, to about 1.270 at eight; in C it rises to about 1.269 at four and then falls back to 1.2675; in D it is flat. Slide 3 of the
[answer slides](../slides/17-dropout-learning-rate-schedules-ema-quiz.md#slide-3--problem-1---architecture) gives every value. Choice: A · B · C · D.

**(b) Attention Residuals** (6 points). *TLDR: Attention Residuals at the default training recipe.*

Replace ordinary residual sums with learned softmax attention over earlier attention/MLP outputs and the embedding (Full Attention Residuals). At the
default d8 recipe, does this give lower, similar, or higher validation loss than ordinary dense d8? Write = for losses within 0.001 NLL (estimated
run-to-run standard deviation), and < or > otherwise.

$L_{\text{AttnRes}}$ □ $L_{\text{dense}}$

### Answer key (quiz page)

**(a) B; (b) <.**

"At these fixed hyperparameters, increasing MoE capacity without additional regularization can hurt in the data-constrained regime through overfitting.
One expert, dense d8, is best here. Full Attention Residuals improves loss. The reference discussion distinguishes capacity and regularization changes from
architecture improvements that can transfer between compute-efficient and data-efficient regimes."

## Q2 — Stochastic regularization (Medium, 20 points)

Write < for a loss reduction greater than 0.001, > for a loss increase greater than 0.001, and = for a difference of at most 0.001. Compare the left model's
loss with the right model's loss in each box. Code changes: Appendix A.2, page 9.

**(a) Attention dropout** (12 points). *TLDR: Dropout alone, model ensembles, and inference-mask ensembles.* Use probability 0.05, with no stochastic
depth.

- **(i) Single model** (4 points). Compare dropout with no dropout: $L_{\text{dropout}, K=1}$ □ $L_{\text{no dropout}, K=1}$.
- **(ii) Ten-model ensemble** (4 points). Compare ensembles trained with and without dropout: $L_{\text{dropout}, K=10}$ □
  $L_{\text{no dropout}, K=10}$.
- **(iii) Inference masks** (4 points). For one dropout-trained model, compare standard inference (dropout off) with averaging prediction probabilities over
  five independent dropout masks (dropout on). Keep the weights fixed: $L_{\text{five masks}}$ □ $L_{\text{standard}}$.

Here $K$ is the number of models in the ensemble.

**(b) Stochastic depth** (8 points). *TLDR: Stochastic-depth composition with dropout and ensembling.*

Stochastic depth (SD) randomly skips residual branches during training:

$$h \leftarrow h + \frac{m}{1 - p_i} f(h), \qquad m = \begin{cases} 0 & \text{with probability } p_i, \cr 1 & \text{otherwise.} \end{cases}$$

Here $f$ is an attention or MLP residual branch; rescaling preserves its expected contribution. (The stream is $h$, and $m$ is the random mask.) For the
six interior block applications, use $p_i = p_{\max} i / 6$. Sample masks independently per sequence, branch, and application (including loop repeats),
shared across tokens and channels. Keep the first and last blocks active. At evaluation use $h \leftarrow h + f(h)$, without masking or rescaling.

At $p_{\max} = 0.05$, SD improves dense d8 loss by about 0.0018. Does this benefit compose with:

- **(i) Attention dropout 0.05** (4 points): $L_{\text{SD+dropout}}$ □ $L_{\text{dropout}}$.
- **(ii) Five-model ensembling, without dropout** (4 points): $L_{\text{SD}, K=5}$ □ $L_{\text{no SD}, K=5}$.

### Answer key (quiz page)

**(a)(i) <; (a)(ii) =; (a)(iii) =; (b)(i) =; (b)(ii) =.**

"Dropout improves a single model, but the ten-model ensemble gain is only 0.00048 NLL, within the 0.001 equality rule. Five inference masks gain 0.000181
NLL over standard inference, also a tie."

"Dropout, stochastic depth and model ensembling provide overlapping regularization benefits here, so the gains do not strongly compose under the stated
recipe. Stochastic depth ties both the dropout-only and five-model-ensemble controls."

## Q3 — Fine-tuning with few samples (Easy, 12 points)

Code changes: Appendix A.3, page 9.

Compare the A6 initializations: related DNA, DCLM text, IID nucleotide noise with BOS, and scratch. Fully fine-tune all parameters for 16 passes with
default WD and linear decay. Average terminal validation loss over three matched seeds and target subsets. (BOS is the beginning-of-sequence token.)

**(a) Fine-tuning LR** (6 points). *TLDR: Learning-rate preference across initializations.*

At 3k samples, which initialization benefits from the smallest LR? Compare each initialization's best LR over
$\lbrace 10^{-5}, 10^{-4}, 10^{-3}, 10^{-2} \rbrace$ and select the one with the smallest loss-minimizing LR. Related DNA · Scratch · Nucleotide
noise · DCLM.

**(b) Initialization** (6 points). *TLDR: Initialization choice at two fine-tuning data budgets.*

At LR 0.003, which initialization is best at each sample count? Each row is worth 3 points: 30 samples, and 30,000 samples, each with the choices
Scratch · Nucleotide noise · DCLM. Choices within 0.001 of the best mean earn full credit.

### Answer key (quiz page)

**(a) Related DNA; (b) 30 samples: Nucleotide noise; 30,000 samples: Scratch.**

"Related-DNA pretraining provides useful features that can be damaged by a large fine-tuning LR. At 30 samples, nucleotide-noise initialization has the best
token-frequency starting point: losses are 1.399301 (noise), 1.682180 (scratch), 2.416366 (DCLM). At 30,000 samples, scratch wins: 1.263640 versus 1.267640
(noise) and 1.264859 (DCLM). DCLM is 0.001219 worse than scratch, outside the full-credit tolerance."

"Lower pretraining loss does not necessarily imply lower fine-tuning loss when the pretraining distribution is mismatched."

## Q4 — Learning rate schedules (Medium, 20 points)

Code changes: Appendix A.4, page 10.

For (a–b), compare constant LR, 5%/10%/20%/50% warmup–stable–decay (WSD), and linear decay. The WSD percentage is the fraction of post-warmup updates spent
linearly decaying to zero. Keep other defaults fixed; average terminal validation loss over three matched seeds.

Choose one schedule per row (2 points each). Any choice within 0.001 of the best mean earns full credit. Otherwise, award 1 point in (a) for an immediately
neighboring schedule column in that row (no wrapping), and in (b) for the next-lowest loss after excluding all full-credit answers in that row.

**(a) Default LR** (10 points). *TLDR: Schedule choice at a fixed learning rate.* Fix peak LR to 0.003. Which schedule is best at each horizon, 16, 32, 64, 128
and 256 epochs?

**(b) Tuned LR** (10 points). *TLDR: Schedule choice after learning-rate tuning.* For each schedule and horizon, select the LR with the lowest three-seed mean
over $\lbrace 0.0001, 0.0003, 0.001, 0.003, 0.01 \rbrace$. Which schedule is best after tuning, at each of the same horizons?

### Answer key (quiz page)

| Epochs | (a) full credit | (a) 1 point | (b) full credit | (b) 1 point |
| --- | --- | --- | --- | --- |
| 16 | Linear | 50% WSD | 5% or 10% WSD | 20% WSD |
| 32 | Linear | 50% WSD | 5% or 20% WSD | 10% WSD |
| 64 | 50% WSD | 20% WSD or Linear | 5% or 10% WSD | Constant |
| 128 | 20% WSD | 10% or 50% WSD | 5% WSD | Constant |
| 256 | 10% or 20% WSD | 5% or 50% WSD | Constant or 5% WSD | 20% WSD |

"At the default LR, constant and WSD schedules are disadvantaged at short horizons. At longer horizons, linear decay overfits while WSD retains a higher LR
for longer. After tuning the LR separately, a short decay phase often performs best."

"Part (a) gives 1 point to an adjacent schedule column after excluding full-credit choices. Part (b) uses the next-lowest loss instead of column adjacency. At
16 epochs, 20% WSD earns 1 point (NLL 1.261187); 50% WSD earns 0 (1.261247)."

## Q5 — Optimization (Medium, 12 points)

Code changes: Appendix A.5, page 10.

**(a) Batch size** (6 points). *TLDR: Batch-size scaling under transferred hyperparameters.*

Vary $B \in \lbrace 16, 64, 256, 1024, 4096 \rbrace$ under the default 32-epoch linear schedule, transferring both LR and WD:

$$\mathrm{LR}(B) = 0.003\sqrt{B/64}, \qquad \mathrm{WD}(B) = 3.2\sqrt{B/64}.$$

Use $\lceil 4800/B \rceil$ warmup updates. Which plot matches mean terminal validation loss across the original and seed-replicated runs? Panels share axes and
the $B = 64$ anchor.

*The figure* (described). Six panels. A dips below the anchor at batch 256 and is high at both ends; B rises gently, to about 1.29 at 4,096; C is flat from 16 to 64
and then rises steeply, to about 1.39; D falls with batch size; E is C with a slightly higher loss at 16 (about 1.269); F is flat. Slide 31 of the
[answer slides](../slides/17-dropout-learning-rate-schedules-ema-quiz.md#slide-31--problem-5---optimization) gives every value. Choice: A · B · C · D · E · F.

**(b) Optimizers** (6 points). *TLDR: Optimizer ranking after learning-rate tuning.*

Tune LR over $\lbrace 0.001, 0.003, 0.01, 0.03, 0.1 \rbrace$ for each optimizer. Then average terminal validation loss over three matched seeds and rank H =
AdamH, M = Muon, S = SAM ($\rho = 0.05$). Keep the other defaults; AdamH uses no WD. Write letters and only < or >, from lowest to highest mean loss. There is
no equality option or tie rule. (AdamH is Hyperball with Adam, and $\rho$ is SAM's radius.)

### Answer key (quiz page)

**(a) C; (b) M < S < H, that is, Muon < SAM < AdamH.** The complete correct ranking earns 6 points.

"Plot C captures the absence of regret from further reducing batch size under the transferred LR and WD rules. After LR tuning, AdamH still trails the standard
AdamW baseline, SAM is comparable to AdamW, and Muon performs best among the three optimizers in this setting."

## Q6 — EMA, sharpness, and generalization (Hard, 12 points)

Code changes: Appendix A.6, page 10.

Use WD 3.2 and three matched seeds. Compare constant LR, constant LR with parameter EMA ($\beta = 0.99$ per update), and linear decay. EMA changes only the
evaluated weights. (EMA is an exponential moving average of the weights, and $\beta$ its decay.)

**(a) Sharpness** (6 points). *TLDR: Sharpness under constant LR, EMA, and linear decay.*

Fix LR to 0.003. Rank mean A3 Adam-preconditioned sharpness at 32 epochs: C = constant, E = constant with EMA, L = linear. This is the largest eigenvalue of
$D^{-1/2} H D^{-1/2}$, where $H$ is the loss Hessian and $D = \sqrt{\hat{v}} + \varepsilon_{\text{Adam}}$ uses saved Adam second moments. Use the constant
trajectory's moments for both C and E. The 0.001 loss rule does not apply to sharpness. Fill in □ < □ < □.

**(b) Loss with LR tuning** (6 points). *TLDR: LR-tuned loss across recipes and horizons.*

Peak LR is tuned over $\lbrace 0.0001, 0.0003, 0.001, 0.003 \rbrace$ separately for each recipe and epoch count. Select the lowest and highest LR-tuned mean
terminal validation loss among these six options (3 points each):

| Choice | Recipe | Epochs |
| --- | --- | --- |
| A | Constant | 32 |
| B | Constant | 256 |
| C | Constant with EMA | 32 |
| D | Constant with EMA | 256 |
| E | Linear | 32 |
| F | Linear | 256 |

Any option within 0.001 of the corresponding extreme earns full credit. After these full-credit ties, the second-best or second-worst loss tier earns 1.5 points,
respectively.

### Answer key (quiz page)

**(a) E < C < L; (b) best D, worst F.** For the best loss, C earns 1.5 points; for the worst, A or B earns 1.5.

"EMA is flattest, constant is in the middle, and linear decay is sharpest."

"LR-tuned mean losses: A 1.263203; B 1.262741; C 1.255432; D 1.252932; E 1.260802; F 1.379972. Best-loss partial credit goes to C. Worst-loss partial credit goes to
A or B, the next-worst loss tier within 0.001."

"Linear decay can enter sharper regions and overfit over long horizons. EMA tracks a low-loss point in the current region without the same increase in sharpness,
and benefits more from the longer horizon here."

## Q7 — Rank the packages (Hard, 12 points)

Code changes: Appendix A.7, page 10. *TLDR: Ranking the six selected intervention packages.*

We construct one package from each question. Rank the interventions from lowest loss to highest loss. This question does not allow any rationales, since they would
be equivalent to previous parts.

Apply each package separately to the default recipe, using single-model terminal validation loss. Use all 30k target sequences; retain each question's stated tuning and
horizon choices.

| Package | Intervention |
| --- | --- |
| Q1 | Best MoE expert count: the best choice from Q1(a). |
| Q2 | Attention dropout with probability 0.05. |
| Q3 | Related-DNA pretrained initialization, then full fine-tuning on all 30k target sequences for 16 passes with tuned LR. |
| Q4 | Sweep LR, epoch count, and LR schedule: the best choice across Q4(b). |
| Q5 | The best LR-tuned optimizer from Q5(b). |
| Q6 | Sweep LR for constant, linear, and constant with EMA at 32 or 256 epochs: the best choice from Q6(b). |

Write package numbers 1–6 in the large boxes and only < or > in the small boxes. For this problem, rank the numerical mean losses strictly; there is no equality
option or 0.001 tie rule.

### Answer key (quiz page)

**3 < 6 < 4 < 2 < 5 < 1.** Each of the 15 correctly ordered pairs of packages earns 0.8 points.

"From best to worst: related-DNA pretraining with full fine-tuning; the best tuned EMA/schedule/horizon recipe; the best tuned LR schedule and horizon; attention
dropout; the best LR-tuned optimizer; and the best MoE expert count, which is dense d8 here."

The losses of the six packages are on slide 55 of the [answer slides](../slides/17-dropout-learning-rate-schedules-ema-quiz.md#slide-55--problem-7---everything).

## Appendix A — Essential code changes (pages 9–10)

"Base: A6 7f0db01. Selected hunks only; green adds code, red removes it. Complete runnable code: answer_key_code.zip." The diffs are reduced here to what they do;
the prose under each heading is the paper's.

- **A.1 Architecture.** "One expert is dense; retain quantile routing, combine weight [the number of experts times the selected expert's router probability], and router WD 0.1. Full AttnRes mixes earlier raw branches and the
  embedding using zero-initialized queries and RMS-normalized keys." The first diff loops over 1, 2, 3, 4, 6 and 8 experts; the second gives every attention and MLP
  sublayer, and the final norm, its own router over the list of all earlier branch outputs.
- **A.2 Stochastic regularization.** "Drop interior attention/MLP branches independently per sequence; keep boundary blocks active. Average probabilities before NLL.
  Use ten model members for dropout and five for SD. Inference masks enable attention dropout only." The ensemble loss is the mean of minus the log of the averaged
  probability.
- **A.3 Full fine-tuning.** "Use nested prefixes of one shuffled pool per seed. Update every parameter; warmup is min(75, updates −1). Select LR from matched-seed
  means."
- **A.4 LR schedules.** "Fraction 0 is constant; 1 is linear. Other fractions specify the post-warmup cooldown. Constant horizons share one trajectory; others train
  separately."
- **A.5 Batch size and optimizers.** "Use warmup ⌈4800/B⌉. SAM uses the same minibatch in both passes, radius 0.05. Muon auxiliary LR is 0.1× matrix LR." Muon
  updates the two-dimensional weights inside the blocks, and AdamW the rest; AdamH runs the assignment's `hyperball` optimizer with weight decay 0. The learning-rate
  screen uses seed 1043.
- **A.6 EMA.** "Start EMA from zero and use β = 0.99. Restore raw weights after evaluation. For curvature, use the same FP32 64 × 1024 held-out probe and
  D−1/2HD−1/2; EMA uses the raw trajectory’s Adam moments. Require convergence; omit WD and terminal-LR scaling from the probe." The average is bias-corrected by
  dividing by $1 - \beta^{t}$ after $t$ updates.
- **A.7 Packages.** "No additional algorithm changes: select the Q1–Q6 recipes separately. The related-DNA package is the model after full fine-tuning on all 30k
  sequences for 16 passes with tuned LR. Use strict mean-loss order, with no rationales."

## Pages S1–S4 — Answer sheet

Boxes for the choices above. For each part of Q1–Q6 there are three fields, "Assignment problem cited", "Observations from the experiment" and "Your rationale".
"Submit all four pages S1–S4. For Q1–Q6, cite the relevant assignment investigation and give observations and a rationale. Q7 allows no rationales."
