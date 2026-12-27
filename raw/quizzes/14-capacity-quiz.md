---
title: "Outcome Prediction Quiz: Capacity (Quiz 5) — question paper and the site's answer key"
catalog_position: 14
pages: "question paper 18 (instructions 1, questions 2-10, appendix 11-14, answer sheet S1-S4)"
source_pdf: https://deep-learning-alchemy.github.io/assets/quizzes/capacity_prediction_quiz.pdf
answer_key: https://deep-learning-alchemy.github.io/quiz-capacity.html (the interactive form; its answer key and explanations are in the page's script, quiz-capacity.js, and are shown when a learner submits)
method: "transcribed from the paper's text layer, which is clean typeset text; equations and tables reconstructed from the layout; the four figures described from the full-size images the quiz page uses (the same figures the answer slides paste in); the appendix diffs reduced to the runs they launch; the answer key, explanations and measured values copied from the quiz page's script"
transcribed_by: "Claude Opus 5.5. Claude Opus 5.6 had downloaded the paper and read its text layer and the quiz page's script before a safety classifier stopped it; it wrote nothing here (see BUILD_LOG.md, run 13)."
---

# Outcome Prediction Quiz: Capacity — question paper and the site's answer key

The fifth of the course's outcome-prediction quizzes, on the second architecture unit, capacity (Tuesday, November 10, 2026). The course
site's schedule calls it "Quiz: Architecture 2", the paper and the quiz page "Outcome Prediction Quiz: Capacity", the answer slides
"Quiz 5 - Capacity" and the video's title "Quiz 5 Review"; all four agree that it is the fifth quiz. The review is on the
[wiki page](../../wiki/14-depth-width-looped-transformers-moe-quiz.md), and the answer slides are in
[the slide file](../slides/14-depth-width-looped-transformers-moe-quiz.md).

The site publishes no typeset solutions for this quiz. It does publish an interactive version of it
([quiz-capacity.html](https://deep-learning-alchemy.github.io/quiz-capacity.html)), which grades a learner's choices in the browser and
then reveals the answer key with a short explanation for each question. That key and those explanations are transcribed below after each
question, under "Answer key (quiz page)". They carry measured values that the answer slides do not print: every loss in Q1, Q2(a), Q3(a)
and Q6, and the four packages' losses in Q4(a).

Every page carries the running heads "Outcome Prediction Quiz: Capacity" and "40 minutes"; they are left out below.

## Page 1 — Instructions

**CS 312 · 40 minutes · 90 points.** "The final answer submission is now four pages instead of the usual two."

*How to answer.* This quiz has six questions. Predict the outcomes using your A5 experiments. Put your name, SUNet ID, choices and
explanations on the four answer pages S1–S4 at the end. Print them double-sided on two sheets; only those pages are graded. Evidence and
reasoning can recover up to 75% of missed points.

*Reference recipe.* Use A5 defaults: d8 ($D = 8$, $W = 512$), vocabulary 4096, context 1024, 600,000 training sequences (614.4M tokens),
batch 64, LR .003 and seed 42. Loss comparisons use the full default validation set; lower is better. Router diagnostics follow A5's
eight-sequence, 128-position example. All LRs below are peak values: use 1% warmup followed by linear decay. Each part states its peak LR
or tuning procedure. LR searches keep seed 42, data order and the full token budget fixed, and select by final validation loss. Parameter
counts include embeddings and the LM head.

Here $D$ is the depth (number of blocks) and $W$ the width.

## Q1 — Loss comparisons (Easy, 12 points)

Code changes from A5: Appendix A.1, page 11.

Use the depth/width comparison from A5 Problem 1. "Normal" means $W/D = 64$; multipliers change this ratio at roughly the d8 parameter
budget (34.6M).

**Lightning round** (12 points; 3 per row). *TLDR: Effect of width and depth on loss at a fixed parameter budget.*

Write <, = or > in each box to compare the models' validation losses; lower loss is better. Train every shape from scratch with peak LR
.003, using the reference recipe. Treat gaps below .02 NLL as ties.

| Model | $D$ | $W$ | $W/D$ | Parameters (M) |
| --- | --- | --- | --- | --- |
| Super wide | 1 | 1280 | 1280.0 | 34.247 |
| 8× normal ratio | 2 | 960 | 480.0 | 34.596 |
| 2× normal ratio | 5 | 640 | 128.0 | 34.947 |
| Normal | 8 | 512 | 64.0 | 34.613 |
| ½× normal ratio | 13 | 416 | 32.0 | 36.041 |
| ⅛× normal ratio | 34 | 256 | 7.5 | 34.428 |
| Super narrow | 62 | 192 | 3.1 | 34.746 |

| Row | Left model's loss | | Right model's loss |
| --- | --- | --- | --- |
| (a) | Super narrow | □ | Super wide |
| (b) | ½× normal aspect ratio | □ | 2× normal aspect ratio |
| (c) | ⅛× normal aspect ratio | □ | 8× normal aspect ratio |
| (d) | Super narrow | □ | Normal |

"Shapes are rounded to match the parameter budget; actual ratios and counts are shown above."

### Answer key (quiz page)

**(a) <; (b) =; (c) <; (d) >.**

"Super narrow: 3.0173; super wide: 3.4325; normal: 2.9318. D13/W416: 2.9473 versus D5/W640: 2.9526, a tie under .02 NLL. D34/W256:
2.9587 versus D2/W960: 3.0771."

"Equal stored parameters do not imply equal readout width, sequential computation or optimization. Very shallow/wide models
underperformed the normal and narrow references at this budget. Neither a blanket 'more width is better' nor 'more depth is better' rule
matches all these comparisons."

## Q2 — Looping (Easy, 20 points)

Code changes from A5: Appendix A.2, page 11.

**(a) More passes at inference** (10 points). *TLDR: Effect of inference pass count on validation loss.*

Use A5's prelude–shared core–coda models, each executing eight layers during training:

| Model | Core blocks | Training passes $R$ |
| --- | --- | --- |
| Two-pass | 3 | 2 |
| Three-pass | 2 | 3 |
| Six-pass | 1 | 6 |

Share all core parameters. After every pass, including the last, apply $h \leftarrow \operatorname{RMSNorm}(h) + h_{\text{prelude}}$ with
non-affine RMSNorm. (Here $h$ is the hidden state and $h_{\text{prelude}}$ the prelude's output.)

Use peak LR .003 for all three models. Keep each trained checkpoint fixed while varying inference passes. Evaluate
$m \in \lbrace 1, R, R+1, 2R \rbrace$ passes on the same held-out inputs without changing weights or the boundary map. Which plot best
shows loss? The x-axis is evaluation passes divided by training passes, $m/R$.

*The figure* (described). Four panels, "Option A" to "Option D", each with three series, "Train R=2" (blue), "Train R=3" (purple) and
"Train R=6" (green). y "Validation NLL", linear, 2.8 to about 3.55; x "Evaluation passes / training passes", linear, ticks 0.25 to 2.00,
with a dashed grey line at 1.00 where each series has a large hollow marker. All four options agree at $m = 1$ and $m = R$ (about 3.11,
3.29 and 3.47 at one pass; about 2.95, 2.97 and 3.02 at the trained count) and differ beyond it: in A the loss rises slightly past the
trained count, in B it keeps falling, in D it rises steeply (to about 3.37–3.43 at $2R$), and C is nearly flat everywhere, with one pass
costing almost nothing. Slide 5 of the answer slides gives every value. Choice: A · B · C · D.

**(b) Growing a looped model** (10 points). *TLDR: Effect of unsharing a loop halfway through training on final loss.*

Use the *plain* six-pass model (no extra boundary RMS or recall). All three plans use peak LR .003, and the reference token budget:

- **Loop:** keep the shared block throughout.
- **Grow:** halfway through training, clone the shared block into six independently trainable copies and continue.
- **Dense:** train standard d8 with independent blocks throughout.

All reset Adam halfway and keep the data and LR clocks. Growth leaves the other weights unchanged. All execute eight layers throughout.
Given $L_{\text{dense}} \lt L_{\text{loop}}$ and $M = (L_{\text{dense}} + L_{\text{loop}})/2$, where does $L_{\text{grow}}$ fall?

- A. $L_{\text{grow}} \ge L_{\text{loop}}$: as bad as or worse than keeping the loop.
- B. $M \le L_{\text{grow}} \lt L_{\text{loop}}$: between the baselines, closer to Loop (or exactly midway).
- C. $L_{\text{dense}} \le L_{\text{grow}} \lt M$: between the baselines, closer to Dense.
- D. $L_{\text{grow}} \lt L_{\text{dense}}$: better than training dense throughout.

### Answer key (quiz page)

**(a) A; (b) C.**

| Training passes | $m = 1$ | $m = R$ | $m = R + 1$ | $m = 2R$ |
| --- | --- | --- | --- | --- |
| 2 | 3.1103 | 2.9510 | 2.9684 | 2.9851 |
| 3 | 3.2895 | 2.9740 | 2.9928 | 3.0066 |
| 6 | 3.4645 | 3.0149 | 3.0350 | 3.0275 |

"Only A is measured; the alternatives are constructed. Loss generally rises beyond the trained pass count."

"Dense throughout: 2.9333; Grow halfway: 2.9805; Loop throughout: 3.0538. The midpoint is 2.9935. Cloning preserves the forward function
immediately, but the copies then receive different occurrence gradients. Growing improves on continuing the loop and ends closer to
Dense, while dense training from initialization still wins here."

## Q3 — Low-rank bottleneck (Medium, 16 points)

Code changes from A5: Appendix A.3, page 12.

Use A5 Problem 2's Softmax, Sigsoftmax, MoS-4 and CPLM. Rank refers to the vocabulary head (per component for MoS); CPLM's copy branch
stays unrestricted. (MoS-4 is a mixture of four softmaxes; CPLM is the copy-paste language model.)

**(a) Interventions on two wide models** (6 points). *TLDR: Effect of readout interventions with and without a rank-64 bottleneck.*

Compare two versions of Q1's **super wide** $D = 1$, $W = 1280$ model:

- **Wide:** the full-rank vocabulary head ($r = 1280$).
- **Wide + rank-64 bottleneck:** the same backbone with an induced rank-64 vocabulary-head bottleneck.

Use peak LR .003 for all methods; extra head parameters are allowed. For each model, compare Sigsoftmax, MoS-4 and CPLM to **its own
Softmax baseline**. Write <, = or > in each box to compare the method's validation loss (left) with its same-rank Softmax loss (right).
Gaps below .02 NLL count as equal (six comparisons, 1 point each).

| Method | Rank 64 | Rank 1280 |
| --- | --- | --- |
| Sigsoftmax | $L_{\text{method}}$ □ $L_{\text{Softmax}}$ | $L_{\text{method}}$ □ $L_{\text{Softmax}}$ |
| MoS-4 | $L_{\text{method}}$ □ $L_{\text{Softmax}}$ | $L_{\text{method}}$ □ $L_{\text{Softmax}}$ |
| CPLM | $L_{\text{method}}$ □ $L_{\text{Softmax}}$ | $L_{\text{method}}$ □ $L_{\text{Softmax}}$ |

**(b) Matching the bottleneck rank** (10 points). *TLDR: Loss of rank-64 MoS-4 relative to the Softmax rank ladder.*

Use the same wide $D = 1$, $W = 1280$ backbone on natural DCLM text. The plot shows Softmax heads with bottleneck ranks 64, 128, 256 and
512; the backbone architecture stays fixed. Train every model from scratch at peak LR .003, seed 42 and the full reference token budget,
measuring final loss on the full validation set.

*The figure* (described). "Wide D1/W1280 backbone on natural DCLM text": one blue series, "Softmax baseline", with printed values
3.6619 at rank 64, 3.5658 at 128, 3.5080 at 256 and 3.4800 at 512. y "Final validation NLL", linear, 3.45 to 3.65; x "Vocabulary-head
bottleneck rank". It is slide 18 of the answer slides.

Replace the rank-64 Softmax head with **MoS-4, rank 64 per component**. Which Softmax bottleneck rank has the **closest final validation
loss** to this model? A. Rank 64 · B. Rank 128 · C. Rank 256 · D. Rank 512.

### Answer key (quiz page)

**(a) Rank 64: =, <, <; rank 1280: =, =, < (Sigsoftmax, MoS-4, CPLM). (b) B, rank 128.**

| Rank | Softmax | Sigsoftmax | MoS-4 | CPLM |
| --- | --- | --- | --- | --- |
| 64 | 3.6619 | 3.6672 | 3.5514 | 3.3988 |
| 1280 | 3.4325 | 3.4309 | 3.4428 | 3.2415 |

"Sigsoftmax ties Softmax at both ranks. MoS-4 improves rank 64 and ties at rank 1280 under the .02 rule. CPLM improves both. Extra head
parameters and compute are allowed."

"Rank-64 MoS-4 has NLL 3.551373. Softmax ranks 64, 128, 256 and 512 have losses 3.661947, 3.565801, 3.507975 and 3.479950. Rank 128 is
closest. This is an empirical loss match, not formal rank equivalence."

## Q4 — MoE routing methods (Medium, 18 points)

Code changes from A5: Appendix A.4, page 12.

Use A5 Problem 3's d8 MoE: four full-size experts per MLP, top-1 routing and $4p_{e^\ast}$ combine weights, except where stated. (Here
$e^\ast$ is the selected expert and $p_{e^\ast}$ its router probability.) This stores more parameters than dense d8. Treat each package
as a separate recipe. Letters A–D are defined independently in (a) and (b).

**(a) Basic router packages** (8 points). *TLDR: Validation-loss comparison of the basic router packages.* Use peak LR .003 for all four.

| Package | Intervention |
| --- | --- |
| A | Random top-1: independent uniform routing per token/application; unit combine weight. |
| B | Frozen top-1: hold a random router matrix fixed; train the backbone and experts. |
| C | Learned top-1: train the router, without a balancing loss. |
| D | Dense: standard d8. |

Write the full ranking of final validation losses, using each package letter once and the symbols <, > and =. Here < means lower loss,
> means higher loss, and = means a tie (gap below .01 NLL).

**(b) Improving the router** (10 points). *TLDR: Validation-loss comparison of the router interventions.*

Choose the package with the lowest final validation loss. Each package starts from the standard learned top-1 router and applies only its
own listed intervention. All four use top-1 dispatch. A–C keep the standard combine weights; D replaces $4p_{e^\ast}$ by 1 in training
and evaluation. For every package, test peak LRs $\lbrace .001, .002, .003, .0045, .006, .009, .0135 \rbrace$. Use each package's lowest
final validation loss.

| Package | Intervention |
| --- | --- |
| A | Cloned expert initialization |
| B | Auxiliary load balancing ($\lambda = .01$) |
| C | Quantile load balancing |
| D | Remove probability combine weight (use weight 1) |

Select only one choice. Credit: best/second/third/fourth = 10/3/3/0 points.

The paper's appendix (page 12) describes the four interventions in words:

- "**A — cloned experts.** Copy one expert's initial weights to all four experts. They then train independently; their weights are not
  tied."
- "**B — auxiliary load balancing.** Add a loss with coefficient .01 that couples each expert's token share to its mean routing
  probability, encouraging a more even allocation of tokens."
- "**C — quantile load balancing.** After each optimizer step, use score quantiles pooled across its microbatches to set expert biases
  for the next step, targeting an equal token share. These biases affect dispatch only; combine weights still use the original router
  probabilities."
- "**D — unit combine weight.** Keep the top-1 expert selection, but replace the selected expert's output multiplier $4p_{e^\ast}$ with
  1 during training and evaluation."

### Answer key (quiz page)

**(a) C = B < D < A: Learned = Frozen < Dense < Random.** "Equivalent chains, including A > D > B = C, earn full credit." **(b) B.**

"In (a), losses are A: 3.0818, B: 2.8917, C: 2.8916, D: 2.9318. The frozen and learned routers tie under .01 NLL. A frozen
input-dependent router is not a fresh uniform random draw at each application; experts and backbone still learn around it. This is not a
fixed-parameter-budget comparison."

"In (b), LR-selected losses are A: 2.9140, B: 2.8690, C: 2.8940, D: 2.9456. B earns 10 points; A and C earn 3 each; D earns 0. Every
package uses the same seven-LR grid, seed 42 and full token budget. The ranking is specific to this recipe and selection procedure."

## Q5 — Router metrics across layers (Hard, 16 points)

Code changes from A5: Appendix A.5, page 13.

**(a) Expert-load CV across layers** (8 points). *TLDR: Variation in expert-load CV across layers.*

Use a plain learned top-1 router with no balancing, native $4p_{e^\ast}$ combine weights and peak LR .006, measured on A5's first eight
validation sequences and first 128 positions. For selected expert counts $n_{\ell,e}$ (the number of tokens that layer $\ell$ sends to
expert $e$), use

$$\mathrm{CV}_ \ell = \frac{\operatorname{std}_ e(n_{\ell,e})}{\operatorname{mean}_ e(n_{\ell,e})}$$

with population standard deviation. Which plot best shows $\mathrm{CV}_ \ell$ across layers?

*The figure* (described). "Plain learned top-1 router, no balancing", four panels "Option A" to "Option D", one red series each; y
"Expert-load CV", linear, 0 to about 1.8; x "Layer", 1 to 8. A falls steadily from about 1.7 to 0.4; B rises from about 0.25 to 1.7;
C is jagged (about 1.73, 0.15, 0.71, 1.60, 1.28, 1.64, 0.82, 1.73); D is nearly flat near 0.6–0.7. Slide 29 of the answer slides gives
every value. Choice: A · B · C · D.

**(b) Router entropy across layers** (8 points). *TLDR: Variation in router entropy across layers.*

Reuse (a)'s checkpoint trained at peak LR .006 and the same held-out inputs, with no further training or LR selection. At each layer,
average the per-token entropy across all four router probabilities:

$$H_\ell = -\frac{1}{T \log 4} \sum_{t=1}^{T} \sum_{e=1}^{4} p_{\ell,t,e} \log p_{\ell,t,e}.$$

Here $T$ is the number of tokens and $p_{\ell,t,e}$ the router probability of expert $e$ for token $t$ at layer $\ell$. This is 1 for
uniform probabilities and 0 for one-hot probabilities. Which plot best matches the trained model? Judge the broad depth pattern, rather
than individual wiggles.

*The figure* (described). Same layout; y "Normalized per-token entropy", linear, 0 to 1. A rises from about 0.20 to 0.83; B is nearly
flat near 0.7; C is V-shaped, falling from about 0.81 to 0.28 at layer 4 and rising back to 0.79; D stays between about 0.6 and 0.8 for
layers 1 to 4 and then falls to about 0.13 at layer 8. Slide 33 of the answer slides gives every value. Choice: A · B · C · D.

### Answer key (quiz page)

**(a) C; (b) D.**

"Expert-load CV by layer: 1.730, 0.152, 0.706, 1.604, 1.284, 1.640, 0.824, 1.732. Layers 1 and 8 nearly collapse to one expert, while
layer 2 is much better balanced. The pattern is not monotonic."

"Entropy by layer: 0.620, 0.760, 0.655, 0.808, 0.559, 0.345, 0.396, 0.130. It is relatively high in early/middle layers, then falls in
later layers, without strict monotonicity."

"Aggregate expert utilization and per-token confidence measure different things. Lower entropy indicates sharper probabilities, not
necessarily better routing or useful specialization. Both plots use the same checkpoint and held-out inputs."

## Q6 — Allocating capacity between loops and experts (Hard, 8 points)

Code changes from A5: Appendix A.6, page 13. *TLDR: Best recipe for fixed unique parameter count and inference FLOPs.*

Use at most dense d8's unique parameter count and inference FLOPs, ignoring the small routing overhead. Every recipe has width 512, a
dense prelude and coda, and eight block applications. Repeat the middle core as shown, sharing all core parameters across passes.

| Package | Passes | Core blocks | Experts per core block | Unique params (M) |
| --- | --- | --- | --- | --- |
| A | 6 | 1 | 6 | 29.37 |
| B | 3 | 2 | 3 | 30.42 |
| C | 2 | 3 | 2 | 31.47 |
| D | 1 | 6 | 1 | 34.61 |

We swept peak LR over $\lbrace .001, .002, .003, .0045, .006, .009 \rbrace$ for each package, using seed 42 and the full reference token
budget. Which package achieves the lowest selected validation loss? Choice: A · B · C · D.

### Answer key (quiz page)

**D. Loss order: D < C < B < A.**

"LR-selected final losses: A: 2.983593, B: 2.975187, C: 2.955496, D: 2.932391. All four select peak LR .003. Dense D leads the
runner-up by 0.023105 NLL."

"All recipes have dense prelude/coda, plain looping and learned top-1 routing with no auxiliary loss. They fit both resource caps, with
eight block applications throughout. This is a single-seed recipe ranking, not a universal optimum."

## Appendix A — the diffs behind the questions

Pages 11–14 of the paper: "Each diff applies independently to the released starter at commit d240711. New recipe functions use A5's
existing model classes and trainer. The combined patch and complete clean A5 folder are included with the answer-code files." Reduced
to what each patch launches or measures:

- **A.1, Q1** (`experiments/a5_capacity/quiz_recipes.py`). `q1_configs()` builds a dense config at LR .003 for each shape (depth,
  width): normal (8, 512), narrow (62, 192), wide (1, 1280), half (13, 416), twice (5, 640), eighth (34, 256) and eight (2, 960).
- **A.2, Q2** (`quiz_recipes.py`). `q2_configs()` builds the two-, three- and six-pass models with A5's `LoopLM`, with
  `boundary_norm=True` and `recall=1.`, at LR .003, plus the released recipes `loop-reset`, `loop-to-unique` and `unique-reset` for
  part (b). `loop_losses(model, tokens, loss)` sets the model's evaluation passes to each of 1, $R$, $R + 1$ and $2R$ in turn and
  returns the loss for each ("Pass the FULL default validation tokens and a batched token-NLL helper").
- **A.3, Q3** (`quiz_recipes.py`). `q3_configs()` ("Fixed wide backbone on natural text: readout interventions and rank ladder") builds
  the depth-1, width-1280 model at LR .003 with each of softmax, sigsoftmax, MoS and CPLM heads at ranks 64 and 1280 (full rank), and
  softmax heads at ranks 128, 256 and 512. `closest_rank(softmax_losses, mos64_loss)` picks the softmax rank whose loss is nearest the
  MoS-4 loss ("ties choose the smaller rank").
- **A.4, Q4** (`quiz_recipes.py`). `q4_configs()` ("Independent recipes: reset A--D between parts; (b) changes one intervention")
  builds `moe-random`, `moe-frozen`, `moe-learned` and `dense` at LR .003 for (a), and `moe-cloned`, `moe-balanced`, `moe-quantile` and
  `moe-unit` at each of the seven learning rates for (b).
- **A.5, Q5** (`quiz_recipes.py`). `q5_configs()` builds one `moe-learned` run at LR .006; `router_layers(model, tokens)` returns the
  per-layer router metrics of A5's diagnostic on the first eight validation sequences and first 128 positions.
- **A.6, Q6** (`experiments/a5_capacity/p3_moe.py`, `p4_looping.py`, `quiz_recipes.py`). The MoE layer's hard-coded four experts become
  a parameter `experts` (the expert weights, the router's output size, the bias buffer, the combine weight $(\text{experts}/k) \thinspace p$,
  the capacity check and the quantile target all use it). A new `LoopMoELM` ("Plain shared core with E learned experts; dense prelude and
  coda") replaces the MLP of every block except the first and last with a learned MoE layer. `q6_configs()` builds packages A–D with 6,
  3, 2 and 1 passes, each with as many experts as passes (D is the dense model), at each of the six learning rates.

## Pages S1–S4 — Answer sheet

Name and SUNet ID ("your Stanford login, e.g. jdoe; not the 8-digit ID number"). "Write <, =, > in comparison boxes; mark one choice
elsewhere. Submit all four pages S1–S4." Each question has three fields per part: "Assignment problem cited", "Observations from the
experiment" and "Your rationale".

The sheet labels the parts Q1 "3 points per row"; Q2 "(a) Inference passes" and "(b) Growing a loop", "10 points per part"; Q3 "(a) 1
point per comparison; method loss on the left, same-rank Softmax loss on the right" and "(b) Closest rank: 10 pts", with options "A:64",
"B:128", "C:256", "D:512"; Q4 "(a) Ranking (A–D): 8 pts" ("Letters in large boxes; <, >, = in small boxes") and "(b) Lowest loss: 10
pts"; Q5 "(a) Expert-load CV" and "(b) Router entropy", "8 points per part"; and Q6 "Lowest loss after LR selection".

The key, as the quiz page grades it:

| Row | Full credit | Partial credit |
| --- | --- | --- |
| Q1 (a), (b), (c), (d) | <, =, <, > (3 points per row) | |
| Q2(a) | A | |
| Q2(b) | C | |
| Q3(a) rank 64: Sigsoftmax, MoS-4, CPLM | =, <, < (1 point each) | |
| Q3(a) rank 1280: Sigsoftmax, MoS-4, CPLM | =, =, < (1 point each) | |
| Q3(b) | B (rank 128) | |
| Q4(a) | C = B < D < A, or an equivalent chain | |
| Q4(b) | B (10 points) | A or C (3 points) |
| Q5(a) | C | |
| Q5(b) | D | |
| Q6 | D | |
