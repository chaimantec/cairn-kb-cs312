# Quiz 2 review — Optimization Hyperparameter Invariants Predictions

Tatsunori Hashimoto (named in the video's title), Stanford CS312, Fall 2026 (Thursday, October 8) ·
[video](https://www.youtube.com/watch?v=hpkd9OYyrXU) (21 min) ·
[answer slides (PDF)](https://deep-learning-alchemy.github.io/assets/quizzes/hyperparameter_scaling_answer_slides.pdf) ·
[quiz paper (PDF)](https://deep-learning-alchemy.github.io/assets/quizzes/hyperparameter_scaling_prediction_quiz.pdf) ·
[interactive quiz with answer key](https://deep-learning-alchemy.github.io/quiz-hyperparameter-scaling.html) ·
[slide-by-slide text](../raw/slides/06-optimization-hyperparameter-invariants-quiz.md) ·
[quiz paper and answer key as text](../raw/quizzes/06-hyperparameter-scaling-quiz.md) ·
[transcript](../raw/transcripts/06-optimization-hyperparameter-invariants-quiz.md)

**What this session establishes.** The second outcome-prediction quiz, on the Optimization 1 unit, asked seven questions that build on
Assignment 2 ("hyperparameter invariants"), and this review gives the measured answer to each with the reasoning that would have found
it. Three ideas carry most of the answers. Depth and width prescriptions such as depth-µP, CompleteP and µP are corrections for how
*aligned* the summed terms are, so the right one depends on whether the blocks or updates are correlated. The product of learning rate
and weight decay, $\eta\lambda$, is the quantity to hold fixed, and the loss grows roughly quadratically in the log of how far it is off.
And trends measured in the assignment, for Hyperball's best learning rate and for the best weight decay against batch size, extrapolate
well, while the best Adam learning rate against batch size does not.

This is the sixth recording in the catalog. It comes after the course's Lecture 4 and before Lecture 5, and it is not a lecture: its
slides are the quiz's answer slides (titled "Quiz 2 solutions"), a separate PDF from the lecture decks. The quiz paper is titled
"Outcome Prediction Quiz: Hyperparameter Scaling", and the course site lists it as "Quiz: Optimization 1". The deck prints no slide
numbers, so "slide N" means PDF page N. Timestamps (≈M:SS) point into the video and the
[transcript](../raw/transcripts/06-optimization-hyperparameter-invariants-quiz.md). The questions are quoted from the quiz paper,
transcribed in [the quiz file](../raw/quizzes/06-hyperparameter-scaling-quiz.md). The course site also has an **interactive version** of
the quiz, whose answer key, with a short explanation for each question, is in the same file and agrees with the answers below.

> **Provenance flag.** Claude Opus 5.6 fetched the materials for this build, rendered every page of the answer slides and viewed all of
> them, with most of their charts at full resolution. Its safeguards then flagged the session, with the category `[frontier_llm]`, and
> Claude Opus 5.5 wrote this page, the slide file, the quiz file and the edited transcript in the same session, from the same images. No separate figure audit was run on this
> deck. The full record is in [BUILD_LOG.md](../BUILD_LOG.md).

## Contents

1. [How the quiz worked](#how-the-quiz-worked)
2. [Q1: Depth scaling with a shared block](#q1-depth-scaling-with-a-shared-block)
3. [Q2: Predicting loss under joint LR and WD changes](#q2-predicting-loss-under-joint-lr-and-wd-changes)
4. [Q3: Extrapolating Hyperball's optimal LR](#q3-extrapolating-hyperballs-optimal-lr)
5. [Q4: Batch size and momentum](#q4-batch-size-and-momentum)
6. [Q5: Does learning-rate transfer survive changing the readout?](#q5-does-learning-rate-transfer-survive-changing-the-readout)
7. [Q6: Hyperball across widths](#q6-hyperball-across-widths)
8. [Q7: Scaling LR and WD to batch size 512](#q7-scaling-lr-and-wd-to-batch-size-512)
9. [Announcements](#announcements)
10. [All answers at a glance](#all-answers-at-a-glance)

## How the quiz worked

Students had 40 minutes for seven questions of 20 points each, 140 points in all (slide 2; quiz paper, page 1). Each question has two
parts: "From the assignment" restates the Assignment 2 setting it starts from, and "This question changes" lists every difference from
it. The paper's appendix prints the complete code of every change and notes that "No experiments need to be run for this quiz." The
correct option earns full points and an adjacent interval half. Each question also has three rationale fields on the answer sheet, the
assignment problem cited, what that experiment showed (with numbers) and why it implies the answer, and a detailed, sound citation "can
return 75% of missed points on a question". The answer slides note the three citation fields too (slide 2); they are the change
announced after the first quiz (see [course logistics](course-logistics.md#quizzes)).

Unless a question says otherwise, every run is the default d8 model of the [d8 model organism](d8-model-organism.md) page, here with
QK-norm, unscaled RoPE and AdamW with $\epsilon = 10^{-8}$, at seed 42, and its outcome is the final validation loss (quiz paper,
pages 1 and 9). Two conventions come from Assignment 2. The **fitted optimum** of a loss–learning-rate curve is the vertex of the
quadratic in log(LR) through the best sampled learning rate and its two grid neighbours. The **transfer penalty** of a learning rate is
its loss minus the fitted minimum loss of the target curve.

Hashimoto thinks this quiz "was maybe a little bit more advanced than the first one", but that you "can reason through quite a few of
the answers, not all of them" (≈0:05). The evidence slides headed "A2" come from the staff's internal playtest of Assignment 2, which
runs through the assignment "completely autonomously" and does not look at the quiz (≈0:50). The answer slides show the quiz's own key
runs at seed 42 and, for most questions, reruns at seeds 43 and 44.

## Q1: Depth scaling with a shared block

**The question** (20 points, "Hard"). The assignment's depth stress test runs five updates on a narrow model (width 64, one attention head)
and compares three ways of scaling with depth $L$. With depth ratio $r = L/2$, each attention and feedforward branch is multiplied by a
residual multiplier $c_L$ before it is added to the residual stream, and the blocks get their own learning rate and Adam $\epsilon$
(quiz paper, Q1):

| Prescription | Residual multiplier $c_L$ | Block learning rate | Block Adam $\epsilon$ |
| --- | --- | --- | --- |
| A. Standard µP | $1$ | $\eta$ | $10^{-8}$ |
| B. Depth-µP | $r^{-1/2}$ | $\eta r^{-1/2}$ | $10^{-8} r^{-1/2}$ |
| C. CompleteP | $r^{-1}$ | $\eta$ | $10^{-8} r^{-1}$ |

The question takes depth 1,000 ($r = 500$) and replaces the 1,000 independent blocks by **one shared block**, a single block applied 1,000
times with shared weights. Part (a) asks, for each prescription, for the ratio $\rho$ of the residual stream's RMS at initialization (the
input to the final RMSNorm) in the shared-block model to that in the model with 1,000 independent blocks: (0, 10), [10, 100), [100, 1000)
or [1000, ∞). Part (b) asks which prescription gives the shared-block model the lowest validation loss after five updates, at the best of
base learning rates .003, .01 and .03, or whether all three are within .005.

**What the assignment showed.** With independent blocks, standard µP's residual RMS grows with depth, to about 33 at depth 1,000 at
initialization and about 15,000 after five updates. Depth-µP keeps it flat, and CompleteP brings it slightly down (slide 5, ≈0:50). After
five updates depth-µP also had the lowest fitted loss at depths 100 and 1,000, about 6.71 and 6.78, against about 6.82 and 6.90 for µP
and 6.90 and 6.91 for CompleteP (slide 9). The slides sum this up as "depth muP worked 'better' and completeP overcorrected" (slide 5), so
a student might expect depth-µP to win again (≈0:50).

![Slide 5 — Evidence from A2](../raw/images/06-optimization-hyperparameter-invariants-quiz/slide-5.jpg)

*Slide 5 — the assignment's independent blocks: residual RMS against depth, at initialization and after five updates; µP (blue) grows, depth-µP (grey) stays flat, CompleteP (orange) dips. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/hyperparameter_scaling_answer_slides.pdf)*

![Slide 9 — From A2](../raw/images/06-optimization-hyperparameter-invariants-quiz/slide-9.jpg)

*Slide 9 — the assignment's five-update sweeps: depth-µP (grey) has the lowest fitted loss at depths 100 and 1,000, CompleteP (orange) the highest. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/hyperparameter_scaling_answer_slides.pdf)*

**Answer (a): options 2, 2, 1.** The measured ratios are 32.2 for standard µP, 28.6 for depth-µP and 1.6 for CompleteP; seeds 43 and 44
fall in the same bins (slide 6, ≈1:40).

![Slide 6 — Answer](../raw/images/06-optimization-hyperparameter-invariants-quiz/slide-6.jpg)

*Slide 6 — the key: left, ρ is about 32 and 29 for standard µP and depth-µP and 1.6 for CompleteP; right, the RMS with independent blocks (blue) and one shared block (orange). [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/hyperparameter_scaling_answer_slides.pdf)*

**Why.** All three prescriptions only rescale what the blocks add to the residual stream, so when you take a ratio the multiplier
cancels for those contributions (≈1:40–2:25). Slide 7 shows it: the sum of the branch contributions grows by a similar factor in all three
cases when the block is shared, about $32\times$, $43\times$ and $34\times$. But the RMS of the residual stream is not only the branch sum, because the
embedding enters it at the bottom. CompleteP's multiplier, $r^{-1} = .002$, makes the branch contributions tiny (0.036 with independent
blocks, 1.20 with the shared one), so the embedding dominates and the RMS barely changes, from 1.00 to 1.56 (slide 7). "Think about the
extreme of zeroing out the residual contribution," the slide suggests. Knowing that CompleteP "was really going to kill the RMS
contributions, and so the embedding would dominate" would have pointed you the right way (≈3:11).

**Answer (b): option 3, CompleteP.** At seed 42 the best shared-block losses after five updates are about 7.09 for CompleteP, 7.10 for
standard µP and 7.19 for depth-µP. Over seeds 42 to 49, CompleteP minus standard µP is negative in all eight, with a median of about
−0.07; depth-µP minus standard µP has a median of about +0.025 and goes both ways (slide 10).

![Slide 10 — Q1b](../raw/images/06-optimization-hyperparameter-invariants-quiz/slide-10.jpg)

*Slide 10 — left, loss after five updates at seed 42, solid for the shared block and dashed for independent blocks (here CompleteP is green); right, CompleteP minus standard µP is below zero at all eight seeds. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/hyperparameter_scaling_answer_slides.pdf)*

**Why.** Hashimoto calls this "really a question about alignment", and maybe easier than part (a) (≈3:11). At initialization the
independent blocks' weights are random, their contributions add like random terms and grow as the square root of the depth, and depth-µP's
$r^{-1/2}$ corrects for exactly that. CompleteP's $r^{-1}$ corrects for the case where everything is aligned. Copying one block 1,000
times is that case: with "perfect correlation", contributions "amplify linearly", so you want the $1/r$ scaling (≈3:58; slide 10:
"complete P targets full alignment. This is exactly the 'block copying' case"). This is the same random-against-aligned counting that
[µP and width scaling](mup-and-width-scaling.md#the-rule-behind-every-step) uses for sums over width.

After the answer a student asks how different "the 2 means" are, and Hashimoto answers "about 0.06" for "this one" (≈4:44). The captions
do not make clear which means are compared or who says the following "That's so close to the 0.05".

## Q2: Predicting loss under joint LR and WD changes

**The question** (20 points, "Medium"). The assignment's $3 \times 3$ grid of peak learning rate (.0015, .003, .006) and weight decay (.1, .2,
.4) is rerun at 1.2288B tokens with **cosine decay to zero** instead of linear decay. Its best cell is learning rate .003 with weight
decay .2 ($\eta\lambda = 6 \times 10^{-4}$), at loss 2.8354. Six other cells are:

| Configuration | Peak LR $\eta$ | WD $\lambda$ | $\eta\lambda$ ($\times 10^{-4}$) |
| --- | --- | --- | --- |
| A | .006 | .1 | 6 |
| B | .0015 | .4 | 6 |
| C | .006 | .4 | 24 |
| D | .0015 | .1 | 1.5 |
| E | .006 | .2 | 12 |
| F | .003 | .4 | 12 |

Part (a) asks which of four orderings of their losses is closest to the measured one; option 1 is
$L_A \lt L_B \lt L_F \lt L_E \lt L_D \lt L_C$. Part (b) asks for C's excess loss over 2.8354: [0, .005), [.005, .015), [.015, .025) or
[.025, ∞).

**Answer (a): option 1.** The measured order is B, A, F, E, D, C, one swapped pair away from option 1 (slide 13). The excess losses over
the best cell are:

![Slide 13 — Q2 Answer](../raw/images/06-optimization-hyperparameter-invariants-quiz/slide-13.jpg)

*Slide 13 — the cosine grid as excess loss over the best cell (left) and the six configurations in order (right): equal products of learning rate and weight decay give similar losses. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/hyperparameter_scaling_answer_slides.pdf)*

| WD \ peak LR | .0015 | .003 | .006 |
| --- | --- | --- | --- |
| .4 | B +0.0006 | F +0.0076 | C +0.0320 |
| .2 | +0.0091 | best (2.8354) | E +0.0091 |
| .1 | D +0.0204 | +0.0041 | A +0.0016 |

**Why.** The assignment's joint sweeps show that the product of learning rate and weight decay "is a very important constant to track":
the loss is low along the diagonal where $\eta\lambda$ is constant and rises as you move off it (≈4:44–5:31; slide 12, whose contours are
ellipses tilted along a line of constant product). A and B keep the best product, E and F double it, and C quadruples it while D quarters
it, which gives the block structure low, middle, high. "There's only really one ordering that's anywhere close to this ordering" (≈5:31).
Slide 12 calls the rule "deviation from optimal is 'best' if you keep the WD*LR sum"; the product is meant.

![Slide 12 — A2 information](../raw/images/06-optimization-hyperparameter-invariants-quiz/slide-12.jpg)

*Slide 12 — the assignment's joint sweeps: loss contours are ellipses tilted along the dashed line of constant learning rate times weight decay. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/hyperparameter_scaling_answer_slides.pdf)*

**Answer (b): option 4.** C's excess is about 0.032 at seed 42, and about 0.0305 and 0.034 at seeds 43 and 44 (slide 16).

![Slide 16 — Answer / rationale:](../raw/images/06-optimization-hyperparameter-invariants-quiz/slide-16.jpg)

*Slide 16 — the quadratic rule applied to the cosine grid: C, four times the best product, lands at about 0.032, just above the rule's 0.03. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/hyperparameter_scaling_answer_slides.pdf)*

**Why: a rule of thumb.** In the assignment's grids the excess loss grows roughly as the square of how far the product is off, counted in
doublings (slide 15, ≈6:17–7:49):

![Slide 15 — Q2b assignment info](../raw/images/06-optimization-hyperparameter-invariants-quiz/slide-15.jpg)

*Slide 15 — left, the best product of learning rate and weight decay falls with the token budget; right, excess loss grows as the square of the log2 error in the product, with k near 0.007 to 0.009 except at the smallest budget. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/hyperparameter_scaling_answer_slides.pdf)*

$$\text{excess loss} \approx k \left( \log_2 \frac{\eta\lambda}{(\eta\lambda)^\ast} \right)^2$$

where $(\eta\lambda)^\ast$ is the best product. The fitted $k$ is 0.0084, 0.0092 and 0.0074 for budgets of 0.3072B, 0.6144B and 1.229B
tokens, and 0.0238 for the smallest, 0.1536B (slide 15). C is four times the best product, two doublings, so $0.0074 \times 2^2 \approx 0.03$
(slide 16). Hashimoto finds that this "bang-on predicts option 4 … I'm actually kind of surprised by how close that ends up being" (≈7:02).
It is rough. On the same chart D, a quarter of the best product, comes out at 0.020, well below the rule's 0.03 (slide 16), and the
assignment's grid points scatter well above their parabolas when the ratio of learning rate to weight decay is far from its best (slide
15). Slide 16 also has a printed slip: it says option 4 is ">=0.25", where the paper's boundary is .025.

Slide 15 also shows the best product falling with the token budget, from about $1.4 \times 10^{-3}$ at 0.15B tokens to about
$4.7 \times 10^{-4}$ at 1.23B, with a fitted line extrapolated to about $3.2 \times 10^{-4}$ at 2.46B. The recording does not discuss that chart.

## Q3: Extrapolating Hyperball's optimal LR

**The question** (20 points, "Easy"). In the assignment, [Hyperball](hyperball.md) was run on every linear-layer weight matrix, including
the readout, with Adam on embeddings and normalization gains at .1041 times the Hyperball learning rate, and no weight decay. The paper
plots the fitted best peak learning rate at 0.1536B, 0.3072B, 0.6144B and 1.2288B tokens, about .0138, .0130, .0121 and .0102 read off
the chart, and asks for the fitted optimum at **2.4576B tokens**, from learning rates .006, .01 and .015: [.0075, ∞), [.0055, .0075),
[.004, .0055) or (0, .004) (slide 17).

![Slide 17 — Q3](../raw/images/06-optimization-hyperparameter-invariants-quiz/slide-17.jpg)

*Slide 17 — the question's chart: Hyperball's fitted best learning rate at four budgets, and the dotted line at 2.4576B tokens where the answer goes. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/hyperparameter_scaling_answer_slides.pdf)*

**Answer: option 1.** The measured fitted optimum is 0.00877, and 0.00889 and 0.00881 at seeds 43 and 44 (slide 19). A least-squares line
through the four given points (slope −0.14 on log–log axes) predicts 0.0096. The measurement falls a little below the line, but in the
same bin, so "just follow the trendline to get the answer (~0.008)" (slide 19).

![Slide 19 — Q3 answer](../raw/images/06-optimization-hyperparameter-invariants-quiz/slide-19.jpg)

*Slide 19 — left, the measured optimum at 2.4576B tokens (green, 0.00877) sits a little below the straight-line fit but above the .0075 bin edge; right, the sweep itself. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/hyperparameter_scaling_answer_slides.pdf)*

**Why.** The point of the question is that, in the assignment's data, Hyperball's best learning rate is close to a straight line on
log–log axes even far out, so the line can be extended; AdamW "does actually have some funky scaling once you go far out" (≈7:49). Slide 18
shows a slightly larger version of the assignment sweep. Hyperball's best learning rate falls steadily from about .0137 at 0.154B tokens to
about .0078 at about 4.9B, while AdamW's rises from about .0024 to about .0036 at 1.23B and falls back to about .0024. At 9.83B tokens,
Hyperball's measured best, about .006, is somewhat below the extended line, but the predicted learning rate loses only about 0.0007 in
loss (2.6656 against 2.6649). "We're not trying to be too fancy here" (≈7:49–8:37).

![Slide 18 — A2 data](../raw/images/06-optimization-hyperparameter-invariants-quiz/slide-18.jpg)

*Slide 18 — the larger playtest sweep: Hyperball's best learning rate (blue) falls along a straight line, while AdamW's (grey) rises and falls. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/hyperparameter_scaling_answer_slides.pdf)*

The 2.4576B sweep on slide 19 also shows Hyperball, with no weight decay, reaching a lower loss (about 2.758 at its fitted optimum) than
the assignment's supplied AdamW runs with weight decay .1 (about 2.768 at their best, .003). The recording does not comment on it.

## Q4: Batch size and momentum

**The question** (20 points, "Easy"). Momentum $\beta_1$ takes three values, A: 0, B: .9 and C: .98, with $\beta_2 = 0.95$, at 614.4M tokens
and two batch sizes:

| Batch size | Peak LR | WD | Loss at $\beta_1 = .9$ |
| --- | --- | --- | --- |
| 8 | .00075 | .1 | 2.936603 |
| 256 | .0015 | 1.944 | 2.968249 |

Part (a) asks for the order of $L_A$, $L_B$ and $L_C$ at each batch size, from four options: 1 is $L_C \lt L_B \lt L_A$, 2 is
$L_A \lt L_B \lt L_C$, 3 is $L_A \lt L_C \lt L_B$, and 4 is $L_B \lt L_C \lt L_A$. Part (b) asks for the cost of removing momentum,
$L_A - L_B$, at each batch size: below .01, [.01, .06), [.06, .15) or at least .15.

**Answer (a): option 1 at batch 8 and option 4 at batch 256.** At batch 8 the losses are 2.9642 for no momentum, 2.9366 for .9 and
2.9257 for .98. At batch 256 they are 3.2186, 2.9682 and 3.0182 (slide 22).

![Slide 22 — Q4 answer](../raw/images/06-optimization-hyperparameter-invariants-quiz/slide-22.jpg)

*Slide 22 — the key runs: at batch 8, more momentum is better; at batch 256, .9 is best and no momentum is far worse. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/hyperparameter_scaling_answer_slides.pdf)*

**Answer (b): option 2 at batch 8 and option 4 at batch 256.** Removing momentum costs 0.0276 at batch 8 (about 0.020 and 0.033 at the
other seeds) and 0.2503 at batch 256 (slide 24). Hashimoto calls the second "a truly catastrophic number" (≈10:56).

![Slide 24 — Part b answer](../raw/images/06-optimization-hyperparameter-invariants-quiz/slide-24.jpg)

*Slide 24 — the cost of removing momentum on a log scale: about 0.028 at batch 8 and 0.25 at batch 256. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/hyperparameter_scaling_answer_slides.pdf)*

**Why.** Both parts can be read off the assignment's momentum sweep, which has a "very characteristic momentum shape – flat in batch 8,
sharp in batch 256" (slide 21, ≈9:22). In the playtest, at batch 8 the loss falls gently from 2.9725 with no momentum to its lowest,
2.9316, at $\beta_1 = 0.98$, and is 2.9360 at 0.99. At batch 256 it falls from 3.2327 to its lowest, 2.9701, at 0.9 and climbs steeply
after, to 3.0235 at 0.98 and 3.1257 at 0.99 (slide 21). So no momentum is worst at both sizes. At batch 8 the optimum is "pretty close
to 0.99", so .98 beats .9 (≈9:22–10:09); slide 22 adds that "knowing the 'default' momentum would help" with that one close call. At batch
256 the curve is "such a big characteristic cup" that .9 is clearly best. This is the lecture's point that momentum pays off at large
batch sizes (≈10:09; see [momentum and preconditioning](momentum-and-preconditioning.md)).

![Slide 21 — A2 data](../raw/images/06-optimization-hyperparameter-invariants-quiz/slide-21.jpg)

*Slide 21 — the assignment's momentum sweep: nearly flat at batch 8 (grey), a sharp cup with its bottom at 0.9 at batch 256 (blue). [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/hyperparameter_scaling_answer_slides.pdf)*

Batch 256's weight decay, 1.944, is the value that slide 34's power law predicts for that batch size (1.943967), and slide 21's loss at
batch 256 and $\beta_1 = 0.9$, 2.970108, is the measured loss at that predicted weight decay in slide 34's table. Neither slide says so.

## Q5: Does learning-rate transfer survive changing the readout?

**The question** (20 points, "Medium"). The assignment compared the course baseline with µP when the width $n$ grows, at 153.6M tokens,
with base width $n_0 = 512$, width multiplier $m = n/n_0$ and base learning rate $\eta$. $G$ is a fixed matrix of standard Gaussian draws
shared by the embedding and the readout:

| Setting | Course baseline | µP |
| --- | --- | --- |
| Embedding initialization | $G/n$ | $G/n_0$ |
| Readout initialization | $G/\sqrt{n}$ | $G/\sqrt{n_0}$ |
| Readout forward multiplier | $1$ | $1/m$ |
| Hidden-matrix peak LR | $\eta$ | $\eta/m$ |

The question introduces **almost-µP**: µP's embedding initialization and hidden-matrix learning rate, but the course baseline's readout
initialization and readout multiplier. It is trained at width 1024 ($m = 2$). Part (a) asks for the ratio of its fitted best learning rate
at width 1024 to that at width 512, $\eta^\star(1024)/\eta^\star(512)$ with $\eta^\star(512) = .002378$: (0, .5), [.5, .8), [.8, 1.25) or
[1.25, ∞). Part (b) asks for its transfer penalty at width 1024 when the learning rate .003 is reused: at least .15, [.06, .15), [.01, .06)
or [0, .01).

**Answer (a): option 3.** The ratio is 0.869 (about 0.88 and 0.85 at seeds 43 and 44). For comparison, µP's is 0.955 and the course
baseline's 0.444 (slide 27).

![Slide 27 — Answer/rationale](../raw/images/06-optimization-hyperparameter-invariants-quiz/slide-27.jpg)

*Slide 27 — left, width-1024 sweeps with each fitted optimum marked x; right, the ratio of best learning rates: 0.44 for the baseline, 0.96 for µP, 0.87 for almost-µP. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/hyperparameter_scaling_answer_slides.pdf)*

**Why.** In the assignment, the baseline's best learning rate falls roughly as one over the width, while µP's stays flat (slide 26: "Linear
LR decay on baseline, flat on muP", ≈11:41). Doubling the width therefore roughly halves the baseline's best rate and leaves µP's alone.
Almost-µP should be somewhere between, and it lands near µP, because "the readout is actually a very small contribution relative to the
rest of the network" (≈11:41–12:29; slide 27). Getting the first-order behaviour right, close to µP or not, was the main thing; the bins
are there for finer separation (≈12:29–13:17).

![Slide 26 — Evidence from assignment](../raw/images/06-optimization-hyperparameter-invariants-quiz/slide-26.png)

*Slide 26 — the assignment's width sweep: the baseline's best learning rate (grey) falls as width grows, µP's (blue) stays flat. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/hyperparameter_scaling_answer_slides.pdf)*

**Answer (b): option 3.** The penalty is 0.0175 (about 0.020 and 0.012 at the other seeds). µP's own penalty is 0.0135, and the course
baseline's 0.1269 (slide 28).

![Slide 28 — Part b](../raw/images/06-optimization-hyperparameter-invariants-quiz/slide-28.jpg)

*Slide 28 — the transfer penalty of reusing .003 at width 1024: 0.127 for the baseline, 0.014 for µP and 0.018 for almost-µP; the table on the left shows µP transferring exactly in the assignment. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/hyperparameter_scaling_answer_slides.pdf)*

**Why.** In the assignment, µP transfers the learning rate directly: at width 1024 the reused .003 was the best grid point, with no gap at
all (slide 28's table, ≈13:17). Almost-µP behaves like µP, so the penalty should be small. It is not zero because the penalty is measured
against the vertex of a fitted quadratic, which no sampled learning rate reaches exactly; "that's why we're in the option 3 bin rather
than the option 4" (≈13:17–14:04; slide 28: "Our measured data is a bit higher due to suboptimality of our fits"). µP's own penalty, 0.0135,
falls in the same bin.

## Q6: Hyperball across widths

**The question** (20 points, "Hard"). The assignment's width sweep in the **course baseline parametrization** (not µP), at 153.6M tokens, is
trained with Hyperball instead of AdamW, at widths 128, 256, 512 and 1024 and learning rates .006, .01, .015, .022, .03 and .045. Part (a)
fits $\eta^\star(n) = c n^p$ to the fitted optima and asks for the exponent $p$: below −.75, [−.75, −.25), [−.25, .25) or at least .25.
Part (b) asks for the transfer penalty at width 1024 of width 512's best sampled learning rate: [0, .005), [.005, .02), [.02, .08) or at
least .08.

**Answer (a): option 2.** At seed 42, $p = -0.561$; at seeds 43 and 44 it is −0.380 and −0.374, all in the same bin. AdamW in the same
parametrization gives $p = -0.96$ (slide 31). The fitted optima at seed 42 are about .027, .020, .013 and .0083.

![Slide 31 — Q6 answer and rationale](../raw/images/06-optimization-hyperparameter-invariants-quiz/slide-31.jpg)

*Slide 31 — left, Hyperball sweeps at four widths, the best learning rate moving left as width grows; right, the fitted exponents, −0.56 to −0.37 for Hyperball against −0.96 for AdamW. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/hyperparameter_scaling_answer_slides.pdf)*

**Why.** Two kinds of evidence point here (≈14:52). In the assignment, the baseline's best learning rate falls as one over the width while
µP's stays constant, and the measured alignment of updates is "roughly around 0.75", closer to the fully aligned case than to the
square-root one (slide 30). And Hyperball normalizes the update and scales it to the Frobenius norm of the weights, so its step size
should go roughly as one over the square root of the width multiplier, where AdamW needed one over $m$ (≈15:39). Slide 31 puts it as

![Slide 30 — Q6 Assignment data](../raw/images/06-optimization-hyperparameter-invariants-quiz/slide-30.jpg)

*Slide 30 — the assignment's width data: the baseline's best learning rate falls with width and µP's does not (left); measured update alignment over five updates, mostly between 0.6 and 0.96 (right). [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/hyperparameter_scaling_answer_slides.pdf)*

$$\text{Hyperball's step} \sim \frac{\eta \Vert W \Vert_F}{\Vert U \Vert_F} \ast \Vert U \Vert_F = O\left(\frac{1}{\sqrt{m}}\right)$$

with $W$ the weights and $U$ the update, and concludes "Base adamW needed $\frac{1}{m}$ scaling in LR, so we expect $\frac{1}{\sqrt{m}}$",
an exponent near −0.5. The slide states this without derivation. Hashimoto says the reasoning "is not too far off" (≈15:39). Another route
is to guess that Hyperball's stabilizing effect puts it between the baseline and µP (≈16:26).

**Answer (b): option 3.** Width 512's best sampled learning rate is .015. At width 1024 the fitted optimum is about .0083, and .015 costs
0.033 (0.041 and 0.050 at the other seeds), against 0.127 for AdamW with the course baseline (slide 32). Hashimoto expected a penalty
"slightly bigger" than µP's but smaller than Adam's, and found this one "a little bit harder for me to guess" while playtesting: "I think
you just have to know the scales of some of these things" (≈16:26–17:14).

![Slide 32 — Part b](../raw/images/06-optimization-hyperparameter-invariants-quiz/slide-32.jpg)

*Slide 32 — the penalty for reusing width 512's best Hyperball learning rate, .015, at width 1024: 0.033 to 0.050 over three seeds, against 0.127 for AdamW. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/hyperparameter_scaling_answer_slides.pdf)*

## Q7: Scaling LR and WD to batch size 512

**The question** (20 points, "Medium"). The default setup at batch size 64 and 614.4M tokens is best at learning rate .003 and weight decay
.2 ($\eta\lambda = 6 \times 10^{-4}$), with loss 2.9178. The batch size goes to **512**, eight times fewer updates, with one of five recipes:

| Recipe | Rule | Peak LR $\eta$ | WD $\lambda$ | $\eta\lambda$ ($\times 10^{-4}$) |
| --- | --- | --- | --- | --- |
| A | Keep both | .003 | .2 | 6 |
| B | LR × √8 | .00849 | .2 | 17 |
| C | LR × 8 | .024 | .2 | 48 |
| D | WD × 8 | .003 | 1.6 | 48 |
| E | LR × √8 and WD × √8 | .00849 | .566 | 48 |

Part (a) asks which recipe gives the lowest loss. Part (b) asks for the cost of keeping the batch-64 pair, $L_A - \min(L_A, \ldots, L_E)$:
[0, .02), [.02, .05), [.05, .15) or at least .15.

**Answer (a): D, weight decay × 8.** D is lowest at every seed: about 3.182, 3.084 and 3.161 at seeds 42, 43 and 44. All five recipes stay
well above the batch-64 reference, 2.918 (slide 35, ≈18:00). Hashimoto calls this "my favorite question of the quiz" (≈17:14).

![Slide 35 — Answer and rationale](../raw/images/06-optimization-hyperparameter-invariants-quiz/slide-35.jpg)

*Slide 35 — batch 512, three seeds per recipe: D (weight decay × 8) is lowest at every seed, and all five are far above the batch-64 reference (dashed). [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/hyperparameter_scaling_answer_slides.pdf)*

**Why.** In the assignment, the best learning rate follows a power law in batch size from 8 to 64, but at 128 and 256 the fitted optima
fall well below the extrapolated line, and using the predicted learning rate at batch 256 costs 0.130 in loss. The best weight decay,
fitted the same way, keeps following its power law: the predicted values at 128 and 256 are as good as the grid's best, or slightly
better (slide 34, "Weight decay scaling is predictable for large batch, LR scaling tapers off"). Hashimoto adds that the
[noisy quadratic model](noisy-quadratic-model.md) alone tells you that "you can't just keep cranking up your learning rate" (≈17:14). So
scaling the weight decay is the better way to raise the product (≈18:00).

![Slide 34 — Assignment data](../raw/images/06-optimization-hyperparameter-invariants-quiz/slide-34.jpg)

*Slide 34 — the assignment's batch sweep: the best learning rate (left) falls below its power law at batches 128 and 256, while the best weight decay (right) stays on its line. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/hyperparameter_scaling_answer_slides.pdf)*

Recipes C, D and E have the same product, $48 \times 10^{-4}$, and their losses still differ, from about 3.18 for D to 3.43 for C at seed
42 (slide 36). How the product is split between learning rate and weight decay matters at this batch size. The same chart has five extra
staff runs, of which (learning rate .0015, weight decay 3.2) is lowest, about 3.06, below D. The recording does not discuss these runs.

![Slide 36 — Part b answer](../raw/images/06-optimization-hyperparameter-invariants-quiz/slide-36.jpg)

*Slide 36 — left, the cost of keeping the batch-64 pair at three seeds; right, loss against the product of learning rate and weight decay: C, D and E share a product and still differ. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/hyperparameter_scaling_answer_slides.pdf)*

**Answer (b): option 3.** Keeping the batch-64 pair costs 0.106, 0.072 and 0.084 at seeds 42, 43 and 44 (slide 36).

**Why.** Recipe A is eight times, three doublings, short of D's product. Slide 36 gives two estimates (≈18:46–19:32). One is a bound:
option 4, at least .15, would make keeping the pair worse than naively scaling the learning rate with the batch, which in the assignment
cost 0.13 at batch 256 (slide 34). The other is Q2's quadratic rule, with about 0.01 per squared doubling: $3^2 \times 0.01 \approx 0.09$
(the slide prints 0.082), "squarely in the middle of the correct interval". Hashimoto finds this "a kind of surprisingly robust rule of
thumb for whatever reason in this quiz" (≈19:32).

## Announcements

Tutorials start, and students should fill out the survey so they can be assigned. The bonus questions submitted with the homework have
not been used so far, but probably will be in tutorials, with bonus points awarded the same way (≈20:17). See
[course logistics](course-logistics.md#tutorials).

## All answers at a glance

| Question | Answer | Measured value (seed 42 unless stated) | Slide |
| --- | --- | --- | --- |
| Q1(a) $\rho$ for A, B, C | 2, 2, 1 | 32.2, 28.6, 1.6 | 6 |
| Q1(b) lowest loss after five updates | 3 (CompleteP) | about 7.09, against 7.10 and 7.19; lower than A at all of seeds 42–49 | 10 |
| Q2(a) loss ranking | 1 | measured B, A, F, E, D, C | 13 |
| Q2(b) $L_C - 2.8354$ | 4, [.025, ∞) | about 0.032 | 13, 16 |
| Q3 optimum at 2.4576B tokens | 1, [.0075, ∞) | 0.00877 | 19 |
| Q4(a) ranking at batch 8 and 256 | 1 and 4 | C < B < A; B < C < A | 22 |
| Q4(b) $L_A - L_B$ at batch 8 and 256 | 2 and 4 | 0.0276; 0.2503 | 24 |
| Q5(a) $\eta^\star(1024)/\eta^\star(512)$ | 3, [.8, 1.25) | 0.869 | 27 |
| Q5(b) transfer penalty of .003 | 3, [.01, .06) | 0.0175 | 28 |
| Q6(a) exponent $p$ | 2, [−.75, −.25) | −0.561 (−0.380, −0.374) | 31 |
| Q6(b) transfer penalty at width 1024 | 3, [.02, .08) | 0.033 | 32 |
| Q7(a) lowest-loss recipe | D (WD × 8) | lowest at seeds 42, 43, 44 | 35 |
| Q7(b) $L_A - \min$ | 3, [.05, .15) | 0.106 (0.072, 0.084) | 36 |

## Related pages

[Quiz 1 review](03-basic-hyperparameter-tuning-scaling-quiz.md) · [Lecture 3](04-noisy-quadratic-model-momentum-weight-decay.md) ·
[Lecture 4](05-mup-muon-scaling-optimizers.md) · [µP and width scaling](mup-and-width-scaling.md) · [Hyperball](hyperball.md) ·
[Weight decay and the effective learning rate](weight-decay-and-effective-learning-rate.md) ·
[Momentum and preconditioning](momentum-and-preconditioning.md) · [Hyperparameter tuning](hyperparameter-tuning.md) ·
[Course logistics](course-logistics.md)
