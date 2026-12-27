---
title: "Outcome Prediction Quiz: Stability (Quiz 4) — question paper and the site's answer key"
catalog_position: 12
pages: "question paper 12 (instructions 1, questions 2-7, appendix 8-10, answer sheet S1-S2)"
source_pdf: https://deep-learning-alchemy.github.io/assets/quizzes/stability_prediction_quiz.pdf
answer_key: https://deep-learning-alchemy.github.io/quiz-stability.html (the interactive form; its answer key and explanations are in the page's script, quiz-stability.js, and are shown when a learner submits)
method: "transcribed from the paper's text layer, which is clean typeset text; equations reconstructed from the layout; the five figures described from the embedded images at native resolution; the appendix diffs reduced to the runs they launch; the answer key and explanations copied from the quiz page's script"
transcribed_by: "Claude Opus 5.5 (the text, the answer key and the appendix); the five figures described by Claude Sonnet 5.6 and checked by Claude Opus 5.5 against the images. Claude Opus 5.6 had downloaded the PDFs and read the text layer before a safety classifier stopped it; it wrote nothing here (see BUILD_LOG.md, run 11)."
---

# Outcome Prediction Quiz: Stability — question paper and the site's answer key

The fourth of the course's outcome-prediction quizzes, on the first architecture unit, stability across depth and time (Thursday,
October 29, 2026). The course site's schedule calls it "Quiz: Architecture 1", the paper and the quiz page "Outcome Prediction Quiz:
Stability", the answer slides "Quiz 4 - Stability", and the video's title "Quiz 4 Review"; all four agree that it is the fourth quiz.
The review is on the [wiki page](../../wiki/12-architecture-stability-depth-time-quiz.md), and the answer slides are in
[the slide file](../slides/12-architecture-stability-depth-time-quiz.md).

The site publishes no typeset solutions for this quiz. It does publish an interactive version of it
([quiz-stability.html](https://deep-learning-alchemy.github.io/quiz-stability.html)), which grades a learner's choices in the browser
and then reveals the answer key with a short explanation for each question. That key and those explanations are transcribed below
after each question, under "Answer key (quiz page)". They carry a few measured values that the answer slides do not print, in Q6.

Every page carries the running heads "Outcome Prediction Quiz: Stability" and "40 minutes"; they are left out below.

## Page 1 — Instructions

**CS 312 · 40 minutes · 100 points.**

*How to answer.* This quiz has six questions. Put your name, SUNet ID, choices, and explanations on the separate answer sheet at the
end. Only that sheet is graded.

Use your assignment experiments to predict the outcomes. Detailed experimental evidence and sound reasoning can recover up to 75% of
missed points. Adjacent loss-regret intervals earn half credit. Each question points to its code diff in Appendix A.

*Reference recipe.* The released A4 recipe uses width 512, vocabulary 4096, context 1024, batch 64, 600,000 fresh training sequences
(614.4M token slots; 9,375 updates), AdamW, linear LR decay with 1% warmup, masked weight decay .1, clipping at 1, and model/data seed
42. Lower validation loss is better.

The transformer is the default 8-block model with RMSNorm, QK normalization, RoPE, and SwiGLU MLPs. The Modern tanh baseline is the
released four-block ModernRNN: each block contains a tanh recurrence and a SwiGLU MLP, both with depth residuals and pre-LayerNorm. The
GRU keeps this depth stack and changes only the recurrent update.

Unless stated otherwise, train each variant from scratch for all 9,375 updates. Select the run with the lowest final validation loss on
that variant's released/reference LR grid; do not select an earlier training checkpoint. All runs use linear decay and the other
defaults above.

Diagnostics use common held-out inputs and FP32. Depth activations are complete block outputs, before the readout norm; embeddings are
excluded. Loss is mean cross-entropy per next-token target.

*Code reference.* The diffs apply independently to the released A4 starter at `4350166`. Questions 1–3 change the measurements;
Questions 4–6 add model variants. Training and execution backends remain those of the release.

## Q1 — Norms across depth (Easy, 12 points)

*From A4 Problem 1.* Match the three trained transformer variants to the activation plots in (a) and gradient plots in (b). Use A–C once
in each part; the two parts use different letter assignments.

For each attention or MLP sublayer, $x$ is the incoming depth stream, $F$ its operation, and $N$ its RMSNorm. The three updates are:

- No pre-norm: $x' = x + F(x)$,
- Post-norm: $x' = N(x + F(x))$,
- No residual: $x' = F(N(x))$.

Each variant changes both attention and MLP sublayers. At each complete block output $x_\ell$, measure $\operatorname{RMS}(x_\ell)$ and
$\operatorname{RMS}(\partial L/\partial x_\ell)$ over batch, time, and features. $L$ is the mean loss over all next-token targets. Diff
against the A4 release: Appendix A.1, page 8.

**(a) Activation RMS** (6 points; 2 per variant).

*The figure* (described). Three panels A, B and C, each one purple series with a marker per block. y "Activation RMS", logarithmic,
$10^{-2}$ to $10^3$, shared; x "Block", 1 to 8. Values about, blocks 1 to 8:

- A: 0.055, 0.059, 0.066, 0.083, 0.11, 0.15, 0.21, 0.39 (a slow rise).
- B: 1.0 at every block (about 0.97 at block 7 and 1.03 at block 8).
- C: 0.23, 0.70, 1.45, 3.1, 6.0, 7.4, 52, 440 (a steep rise).

The quiz page's description of the same figure: "A grows gradually, B stays near one, and C grows much faster, reaching hundreds."
Slide 3 of the answer slides shows it with the answer labels.

**(b) Activation-gradient RMS** (6 points; 2 per variant). The shared logarithmic y-axis is broken between $10^{-8}$ and $10^{-6}$.

*The figure* (described). Three panels A, B and C, one purple series each. y "Gradient RMS", logarithmic and broken, shared:
$10^{-6}$ to $10^{-3}$ above the break (one decade per tick), $10^{-20}$ to $10^{-8}$ below it (four decades per tick); x "Block", 1 to 8.
Values about, block 1 to block 8:

- A: from $2.8 \times 10^{-6}$ rising to $1.5 \times 10^{-5}$ at block 7, then $1.3 \times 10^{-5}$ at block 8.
- B: wholly below the break, from $2 \times 10^{-20}$ rising through $4 \times 10^{-17}$ at block 5 and $5 \times 10^{-14}$ at block 7 to
  $6 \times 10^{-9}$ at block 8.
- C: about $4.2 \times 10^{-4}$ for blocks 1 to 3, then falling to $3.8 \times 10^{-5}$ at block 8.

Slide 5 of the answer slides shows it with the answer labels and every block's value.

### Answer key (quiz page)

**(a) No pre-norm: A; Post-norm: B; No residual: C. (b) No pre-norm: C; Post-norm: A; No residual: B.**

"Post-norm keeps the activation norms flat, while removing residuals produces much faster, less controlled growth. Without residuals,
gradients vanish severely in earlier layers. With post-norm, gradient paths to earlier layers pass through more normalizations and their
scale factors, so earlier-layer gradients are smaller. No pre-norm has larger gradients for earlier layers."

## Q2 — RNNs and transformers across depth (Medium, 16 points)

*From A4 Problems 1–2.* Compare the four-block Modern tanh baseline and default eight-block transformer. Train from scratch with the
released recipe and the learning rates specified below. Diff against the A4 release: Appendix A.2, page 8.

**(a) Stream growth** (4 points). Use the released default LRs: .003 for the transformer and .001 for the RNN, without tuning. Let
$x_\ell$ be the stream after complete block $\ell$, including its MLP and depth skips. On the same four held-out sequences, measure

$$R = \frac{\operatorname{RMS}(x_4)}{\operatorname{RMS}(x_1)}$$

for both models. RMS averages over batch, time, and features. Which model has the larger $R$ from layer 1 to layer 4? Choose Within 50%
if $\max(R_T, R_R)/\min(R_T, R_R) \le 1.50$; otherwise choose the larger ratio.

Options: Transformer · RNN · Within 50%.

**(b) Which family benefits more?** (12 points; 4 per row). Apply each row to both model families. Here $N$ is the released RMSNorm
(transformer) or LayerNorm (RNN). Tune each before/after model independently, using the same grid for every variant within its family:
all transformer variants over $\lbrace .00075, .0015, .003, .006, .012 \rbrace$, all RNN variants over
$\lbrace .00025, .0005, .001, .002, .004 \rbrace$.

| Row | Before | After |
| --- | --- | --- |
| (i) | No pre-norm: $x + F(x)$ | Pre-norm: $x + F(N(x))$ |
| (ii) | Pre-norm: $x + F(N(x))$ | Post-norm: $N(x + F(x))$ |
| (iii) | No RoPE | RoPE |

For each family, compute $I = L^\star_{\text{before}} - L^\star_{\text{after}}$ for $L^\star$ as LR-tuned final validation loss. Choose
Transformer if $I_T - I_R \ge .02$ (the transformer benefits more from the intervention), RNN if $I_R - I_T \ge .02$ (the RNN benefits
more from the intervention), and Similar if $\lvert I_T - I_R \rvert \lt .02$ (both have similar benefits).

### Answer key (quiz page)

**(a) Within 50%. (b) (i) Transformer; (ii) RNN; (iii) Transformer.**

"The stream norm growth is comparable for both models: activation growth over depth is not specific to attention. The RNN has natural
norm control from its tanh components, so normalization has less effect on its training stability or loss. Pre-norm helps the
transformer more; post-norm hurts it more, so the RNN has the larger benefit in (ii). RNNs already have temporal structure, whereas
positional encodings are much more important for a transformer."

## Q3 — RNNs and transformers across time (Easy, 20 points)

*From A4 Problem 2.* Compare the default transformer, Modern tanh baseline, and GRU. Diff against the A4 release: Appendix A.3, page 8.

**(a) Context removal** (12 points; 4 per curve). Match A–C to GRU, Modern tanh baseline, and transformer, using each once. For each
target, retain the most recent $K$ inputs and initial BOS, restart recurrent states, and preserve transformer positions. Score the same
final target and subtract its loss with all 1,023 inputs retained. The curves average these paired loss increases over 128 targets.
Moving left removes more context.

*The figure* (described). One chart; y "Last-target loss increase", linear, 0 to 7; x "Recent input tokens retained, K (BOS also
kept)", logarithmic, labelled 1, 4, 16, 64, 256, 1023, with a further point at about 512. Each curve has a shaded band. Values about, at
$K$ = 1, 4, 16, 64, 256, 512 and 1023:

- A (purple, dashed, circles): 2.22, 0.74, 0.26, 0.11, 0.02, 0, 0.
- B (blue, solid, squares): 6.15, 1.49, 0.48, 0.22, 0.05, −0.01, 0.
- C (orange, dash-dot, triangles): 1.90, 0.52, 0.15, 0.02, 0, 0, 0.

**(b) Temporal gradients** (8 points; 4 per row). For the Modern tanh baseline, match A–D to the last-token gradient
$g_{\text{last}}(t) = \operatorname{RMS}(\partial L_T/\partial h_{1,t})$ and full-loss gradient
$g_{\text{full}}(t) = \operatorname{RMS}(\partial \bar L/\partial h_{1,t})$, where $\bar L = T^{-1}\sum_{s=1}^{T} L_s$, with respect to
the hidden state in layer 1. Choose exactly one plot per row, using two different letters; the other two plots are distractors.

*Details:* RMS averages over batch and hidden features. The panels are normalized, smoothed sketches where we divide each curve by its
maximum, then interpolate in log space through 32 time positions. The y-axis is logarithmic.

*The figure* (described). Four panels A to D, one purple curve each. y "Relative gradient RMS (smoothed sketch)", logarithmic,
ticks $10^{-18}$, $10^{-12}$, $10^{-6}$, $10^0$; x "Token index", 1 to 1023.

- A: V-shaped: 1 at token 1, down to about $10^{-9}$ at 512, back up to 1 at 1023.
- B: falling throughout, from 1 at token 1 to about $10^{-17}$ at 1023.
- C: the mirror image of B, rising from about $10^{-17}$ at token 1 to 1 at 1023.
- D: flat, 1 at token 1 and about 0.3 to 0.5 from there to the end.

Rows: last-token loss gradient, $L = L_T$ (A, B, C or D); full-loss gradient, $L = T^{-1}\sum_{s=1}^{T} L_s$ (A, B, C or D).

### Answer key (quiz page)

**(a) GRU: A; Modern tanh baseline: C; Transformer: B. (b) Last-token loss gradient: C; Full-loss gradient: D.**

"Transformers make greater use of context and are hurt most by removing tokens. The GRU retains somewhat more useful context than the
Modern tanh baseline. For the last-token objective, gradients decrease exponentially with distance from the last token, giving curve C.
Averaging the full sequence loss gives a contribution from each token's objective, producing the roughly flat curve D."

## Q4 — Pinning residual-stream norms (Hard, 10 points)

*From A4 Problems 1 and 3.* Use the default 8-block transformer. Choose the final loss-regret interval
$\Delta = L_{\text{changed}} - L_{\text{control}}$ for the intervention below. Diff against the A4 release: Appendix A.4, page 9.

**Pin stream norms halfway through training.** At update 4,688 of the LR .003 baseline, fork two continuations. One continues unchanged.
In the other, after each attention/MLP residual addition $y$, apply

$$y \leftarrow s_j \thinspace y / \operatorname{RMS}(y),$$

where $s_j$ is the mean tokenwise RMS on 16 validation sequences at the fork. Compare this constraint with the unchanged continuation at
update 9,375. How much does the loss change after this modification? Choose the final loss-regret interval
$\Delta = L_{\text{changed}} - L_{\text{control}}$.

The loss-regret choices, used again in Q5(a):

| Choice | Loss regret |
| --- | --- |
| A | $\Delta \lt -.02$ (improves) |
| B | $-.02 \le \Delta \lt .02$ (little change) |
| C | $.02 \le \Delta \lt .05$ |
| D | $.05 \le \Delta \le .15$ |
| E | $\Delta \gt .15$ or all tried runs diverge |

### Answer key (quiz page)

**B.** Half credit for A or C (the adjacent intervals).

"The loss gap is 0.0043, effectively no impact from pinning. Partway through training, norms are still changing but their depth profile
is somewhat stable. Fixing those targets has little effect on final loss. Pinning to the values at initialization instead prevents
effective training, so when the norms are pinned matters."

## Q5 — Residual designs across depth (Medium, 22 points)

*From A4 Problems 1 and 3.* Use the default 8-block transformer and released training recipe. Diff against the A4 release: Appendix
A.5, page 9.

**(a) Keep only a whole-block skip** (10 points). The default block has an attention skip and an MLP skip:

$$u = x + A(N_1(x)), \qquad y = u + M(N_2(u)),$$

where $A$ is attention, $M$ is the MLP, and $N_1$, $N_2$ are RMSNorms. Replace this rule by

$$y = x + M(N_2(A(N_1(x)))),$$

removing both internal skips and keeping one skip from the block input $x$ to its output $y$. Train from scratch and tune over
$\lbrace .001, .003, .009 \rbrace$; compare with the separately tuned default transformer. Choose the final loss-regret interval
$\Delta = L_{\text{changed}} - L_{\text{control}}$, from the choices A–E of Q4.

**(b) Read across depth** (12 points). Separately train the full default attention-residual transformer at LR .006. Which strip best
matches the final read router's attention over sources, immediately before the output norm/head?

Source 0 is the embedding; sources 1–16 are the raw attention/MLP outputs in depth order (odd: attention; even: MLP). Average over all
1,023 input positions of four held-out sequences. One strip is measured; three are constructed alternatives. Box values are rounded
percentages, with a shared color scale.

*The figure* (described). Four strips A to D over "Source index" 0 to 16, coloured on a shared scale "Attention weight", 0% to
60%. Every printed cell, in percent:

| Strip | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 0.1 | 0.1 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.8 | 1.3 | 1.9 | 2.1 | 3.2 | 4.7 | 6.3 | 10.4 | 12.7 | 55.0 |
| B | 11.7 | 23.3 | 10.5 | 3.4 | 8.9 | 2.5 | 7.5 | 3.1 | 3.9 | 0.6 | 2.3 | 4.0 | 2.3 | 0.4 | 5.9 | 2.1 | 7.6 |
| C | 55.0 | 12.7 | 10.4 | 6.3 | 4.7 | 3.2 | 2.1 | 1.9 | 1.3 | 0.8 | 0.5 | 0.4 | 0.3 | 0.2 | 0.1 | 0.1 | 0.1 |
| D | 7.6 | 2.1 | 5.9 | 0.4 | 2.3 | 4.0 | 2.3 | 0.6 | 3.9 | 3.1 | 7.5 | 2.5 | 8.9 | 3.4 | 10.5 | 23.3 | 11.7 |

A decays geometrically towards the embedding from 55.0 on source 16, C is A reversed, and B is D reversed.

Options: A · B · C · D.

### Answer key (quiz page)

**(a) D, about 0.1 loss regret** (half credit for C or E). **(b) D.**

"A skip around the whole block still permits training, but costs about 0.1 loss compared with separate attention and MLP residuals.
Each block is only two sublayers, so removing its internal skips is not catastrophic. The measured final-read attention in (b) pays
somewhat more attention to later sources. Later layers already contain information from earlier layers; the strongest source is
attention source 15 at 23.3%."

## Q6 — Changing the recurrent update (Hard, 20 points)

*From A4 Problem 4.* Change the temporal update of the modern tanh baseline. Here $x_t$ is the normalized input to a recurrent cell and
$h_t$ is its internal state carried to the next time step, before the depth MLP. Every layer starts with $h_0 = 0$ and has its own
learned weights. Diff against the A4 release: Appendix A.6, page 10.

**(a) Rank four designs** (12 points). Let $c_t = \tanh(W x_t + U h_{t-1} + b)$.

- A, Modern tanh baseline: $h_t = c_t$.
- B, Time residual: $h_t = h_{t-1} + c_t$.
- C, Normalized time residual: $s_t = h_{t-1} + c_t$, and

$$h_t = \frac{s_t}{\sqrt{\frac{1}{512}\sum_{j=1}^{512} s_{t,j}^2 + 10^{-5}}}.$$

- D, Full GRU: the update below.

The full GRU update is

$$\begin{aligned} r_t &= \sigma(W_r x_t + U_r h_{t-1} + b_r), \cr z_t &= \sigma(W_z x_t + U_z h_{t-1} + b_z), \cr \tilde h_t &= \tanh(W_h x_t + U_h (r_t \odot h_{t-1}) + b_h), \cr h_t &= (1 - z_t) \odot h_{t-1} + z_t \odot \tilde h_t. \end{aligned}$$

Here $\sigma$ is sigmoid and $\odot$ is elementwise multiplication.

Tune all four designs over the same LR grid $\lbrace .001, .002, .004 \rbrace$. Let $L^\star_A, \ldots, L^\star_D$ be their best final
validation losses. Rank lowest to highest loss, using >, <, and = (for losses within 0.01). Each correctly ordered pair earns 2 points.

**(b) Fixed versus learned write gate** (8 points). Keep the GRU's learned reset gate and candidate. Replace its write gate by a constant
$z$, shared across all channels, layers, and time steps:

$$h_t = (1 - z) h_{t-1} + z \tilde h_t, \qquad h_0 = 0.$$

Train from scratch, tuning $z \in \lbrace 0.0, 0.25, 0.5, 0.75, 1.0 \rbrace$ and LR $\eta \in \lbrace .001, .002, .004 \rbrace$. Compare
the best model with a fixed $z$ with the full GRU from (a), tuned over the same LR grid. Which interval contains the final validation loss gap

$$\Delta = \min_{z, \eta} L_{\text{fixed}}(z, \eta) - \min_{\eta} L_{\text{GRU}}(\eta)?$$

| Choice | Gap |
| --- | --- |
| A | $\Delta \le 0$ |
| B | $0 \lt \Delta \le .05$ |
| C | $.05 \lt \Delta \le .10$ |
| D | $.10 \lt \Delta \le .15$ |
| E | $\Delta \gt .15$ |

### Answer key (quiz page)

**(a) D < A < C < B: GRU < Modern tanh baseline < Normalized time residual < Time residual. (b) E: $\Delta = +0.1982$** (half credit
for D).

"Best final losses in (a) are D: 3.1813, A: 3.5160, C: 3.5565, and B: 5.4757. Adding temporal residuals accumulates hidden-state norm
and can produce unstable gradients. Normalization improves that stability but still hurts performance relative to the baseline."

"The tuned fixed write gate significantly underperforms the learned, input-dependent gate. Fixed values .25, .5, and .75 perform
similarly, whereas learned gates vary across layers and inputs and often approach 0 or 1. Their ability to turn writing on and off
matters beyond the mean gate value."

## Appendix A — the diffs behind the questions

Pages 8–10 of the paper: "Each patch applies independently to assignments commit 4350166. Q1–3 add diagnostic helpers; Q4–6 add model
subclasses. Red lines are removed; green lines are added. All runs keep the released `training_config`, including linear decay and RMS
logging." Reduced to what each patch measures or launches:

- **A.1, Q1: complete-block norms** (`experiments/a4_stability/diagnostics.py`). "Select complete block outputs from each released
  variant's LR-selected checkpoint." A helper `block_norms(report, field)` takes every second row of the report's depth profile ("Every
  block has two branches; omit embeddings and the readout norm").
- **A.2, Q2: ratios and gains** (`diagnostics.py`). "Q2(a): default LRs .003/.001 (transformer/RNN). Q2(b): tune on the listed grids;
  compute before-minus-after loss." Two helpers: `depth_ratio(first_block, last_block)`, the last block's value over the first's, and
  `loss_gain(before, after)`, the difference.
- **A.3, Q3: context and both gradient objectives** (`diagnostics.py`). "Use the release's `context_loss(model, tokens, K,
  preserve_first=True)` on 128 paired targets. Its profile already computes both full-loss and last-token gradients while retaining the
  true internal recurrent states. Use the first four validation sequences from the Modern tanh baseline." Helpers:
  `context_increase(truncated, full)`, the truncated loss minus the full one; and `temporal_sketch(report, objective)`, which takes the
  hidden-gradient RMS of the first sequence, divides by its maximum, interpolates its logarithm (floored at $10^{-18}$) through 32 evenly
  spaced time positions, and renormalizes to a maximum of 1.
- **A.4, Q4: norm pinning** (`experiments/a4_stability/p1_transformer_depth.py`). "Fork update 4,688 including optimizer and RNG state.
  Measure 16 RMS values $s_j$ in FP32 on the first 16 validation sequences, then fix these targets and rescale each residual output to
  its target RMS. All weights keep learning. Continue both branches to 9,375 with the same batches and remaining LR schedule." A subclass
  `PinnedNormTransformer` ("Freeze residual RMS targets; existing learned RMSNorm gains keep training") takes one target per branch, and
  after each branch multiplies the stream by its target over its tokenwise RMS.
- **A.5, Q5: residual designs** (`p1_transformer_depth.py`, `diagnostics.py`). "For (a), keep a skip around each complete attention–MLP
  composition, removing its internal skips. Train from scratch on the stated three-rate grid." A subclass `BlockSkipTransformer` ("Only
  the whole block has a skip: x + M(N2(A(N1(x))))") uses the release's `NoResidual` inside each block and adds `x = x + block(x)` around
  it. "For (b), use the released AttentionTransformer, with block size 1, at LR .006. Apply the release's `profile(model, tokens)` to
  four validation sequences; the helper selects the final read's mean routing weights. The model is unchanged. The three distractors are
  synthetic probability vectors." The helper `final_read_weights(report)` returns router 16's softmax ("Full 8-block AttnRes: embedding
  plus 16 raw attention/MLP outputs. The released profile already averages each router over batch and time.").
- **A.6, Q6: temporal update variants** (`experiments/a4_stability/p4_recurrent_updates.py`). "A is the Modern tanh baseline (released
  ModernRNN); D is the released GRU. The subclasses below keep the modern depth stack and change only the recurrent update. The reset gate
  stays learned for every fixed write gate z. All designs in Q6(a) and Q6(b) use the same LR grid {.001, .002, .004} and the release's
  linear schedule." `FixedWriteGRU` ("Learn the reset gate and candidate; fix the write gate z") replaces the GRU cell's update gate by a
  constant `write` in $[0, 1]$, default .5. `TimeResidualRNN` uses a cell whose step returns $h$ plus the tanh step;
  `NormalizedTimeResidualRNN` divides that by its root mean square plus $10^{-5}$ inside the root.

## Pages S1–S2 — Answer sheet

Name and SUNet ID ("your Stanford login, e.g. jdoe; not the 8-digit ID number"). "Write the matching letters or check a choice. Only
these two pages are graded." Each question has one row of boxes per part and three fields per part: "Assignment problem cited",
"Observations from the experiment" and "Your rationale".

The sheet labels Q2's parts "(a) Larger ratio: 4 pts" and "(b) Change 12 pts; 4/row", and names Q2(b)'s rows "(i) No pre-norm →
pre-norm", "(ii) No post-norm → post-norm" and "(iii) No RoPE → RoPE". *Printed slip:* row (ii) compares pre-norm with post-norm (page
3 and the quiz page: "Pre-norm → post-norm"), not "no post-norm" with post-norm. The other rows are Q1 "(a) Activation 6 pts; 2 each",
"(b) Gradient 6 pts; 2 each"; Q3 "(a) Context: 12 pts; 4/curve", "(b) Pick one plot per row 8 pts; 4/row"; Q4 "Fix stream RMS
halfway"; Q5 "(a) Only a whole-block skip 10 pts", "(b) Routing pattern: 12 pts"; Q6 "(a) Rank: 12 pts; 2/pair", "(b) Loss gap: 8
pts".

The key, as the quiz page grades it:

| Row | Full credit | Half credit |
| --- | --- | --- |
| Q1(a) No pre-norm, Post-norm, No residual | A, B, C | |
| Q1(b) No pre-norm, Post-norm, No residual | C, A, B | |
| Q2(a) | Within 50% | |
| Q2(b) (i), (ii), (iii) | Transformer, RNN, Transformer | |
| Q3(a) GRU, Modern tanh baseline, Transformer | A, C, B | |
| Q3(b) last-token, full-loss | C, D | |
| Q4 | B | A, C |
| Q5(a) | D | C, E |
| Q5(b) | D | |
| Q6(a) | D < A < C < B (2 points per correctly ordered pair) | |
| Q6(b) | E | D |
