# Quiz 3 review — Optimization Loss Landscapes Predictions

Tatsunori Hashimoto (named in the video's title), Stanford CS312, Fall 2026 (Tuesday, October 20) ·
[video](https://www.youtube.com/watch?v=EIxxGpRHZHQ) (23 min) ·
[answer slides (PDF)](https://deep-learning-alchemy.github.io/assets/quizzes/optimization2_answer_slides.pdf) ·
[quiz paper (PDF)](https://deep-learning-alchemy.github.io/assets/quizzes/optimization2_prediction_quiz.pdf) ·
[official solutions (PDF)](https://deep-learning-alchemy.github.io/assets/quizzes/optimization2_solutions.pdf) ·
[interactive quiz with answer key](https://deep-learning-alchemy.github.io/quiz-optimization-2.html) ·
[slide-by-slide text](../raw/slides/09-optimization-loss-landscapes-quiz.md) ·
[quiz paper and solutions as text](../raw/quizzes/09-optimization2-quiz.md) ·
[transcript](../raw/transcripts/09-optimization-loss-landscapes-quiz.md)

**What this session establishes.** The third outcome-prediction quiz, on the Optimization 2 unit, asked seven questions built on
Assignment 3 (loss landscapes), and this review gives the measured answer to each with the reasoning that would have found it. Three ideas
carry most of the answers. Weight averaging works only while two runs still share a basin, and a higher learning rate or a longer
separate stretch of training breaks that sooner. A change of learning rate leaves a transient that lasts about $1/(\eta\lambda)$ updates,
around 3,300 on the course's model, and its lasting cost is set by the *area* of learning rate removed, not by the shape of the change. And
sharpness is moved by things that leave the loss nearly unchanged: weight decay pushes it up through a rescaling symmetry with the RMSNorm
gains, deeper networks reach the edge of stability sooner, and the edge itself sits above $2/\eta$ at a large step size.

This is the ninth recording in the catalog. It comes after the course's Lecture 6 and before [Lecture 7](10-signal-propagation-residual-connections.md), and it is not a lecture: its
slides are the quiz's answer slides. **Naming:** the slides call this "Quiz 3 solutions", the quiz paper "Outcome Prediction Quiz:
Optimization 2" and the course site "Quiz: Optimization 2"; the video's title calls it "Quiz 2 Review". It is the course's third quiz,
after [Quiz 1](03-basic-hyperparameter-tuning-scaling-quiz.md) (Basics) and [Quiz 2](06-optimization-hyperparameter-invariants-quiz.md)
(Optimization 1). The deck prints no slide numbers, so "slide N" means PDF page N. Timestamps (≈M:SS) point into the video and the
[transcript](../raw/transcripts/09-optimization-loss-landscapes-quiz.md). The course also published typeset **official solutions** with
tables of measured values; they are cited as "solutions" with the question number, and transcribed with the questions in
[the quiz file](../raw/quizzes/09-optimization2-quiz.md). The site's **interactive version** of the quiz reveals the same key, with a
shortened form of the solutions.

> **Provenance flag.** Claude Opus 5.6 fetched the materials for this build, rendered every page of the answer slides and viewed all
> 39, with four of the charts at full resolution. Its safeguards then flagged the session, with the category `[frontier_llm]`, and
> Claude Opus 5.5 wrote this page, the slide file, the quiz file and the edited transcript in the same session, from the same images and
> the text layers of the paper and the solutions. No separate figure audit was run on this deck. The full record is in
> [BUILD_LOG.md](../BUILD_LOG.md).

## Contents

1. [How the quiz worked](#how-the-quiz-worked)
2. [Q1: Basins](#q1-basins)
3. [Q2: Fixing a mis-set peak learning rate mid-run](#q2-fixing-a-mis-set-peak-learning-rate-mid-run)
4. [Q3: Weight averaging with an EMA](#q3-weight-averaging-with-an-ema)
5. [Q4: Dips and rewarms](#q4-dips-and-rewarms)
6. [Q5: Full-batch gradient descent at the edge](#q5-full-batch-gradient-descent-at-the-edge)
7. [Q6: Weight decay as a sharpness knob](#q6-weight-decay-as-a-sharpness-knob)
8. [Q7: Training in the top subspace](#q7-training-in-the-top-subspace)
9. [All answers at a glance](#all-answers-at-a-glance)

## How the quiz worked

There are seven questions, 130 points in all: 20 points each for Q1 to Q6 and 10 for Q7 (quiz paper, page 1). Each question has three
instructions. "From the assignment" restates the Assignment 3 setting it starts from, "This question changes" says in words what is
different, and "the diff" is the exact code patch to the released Assignment 3 starter that produced the answer key, printed in the
appendix. Options given as sketches are judged on shape. In rows whose options are ordered, the option next to the correct one earns half
the points. As in Quiz 2, three rationale fields per question (the assignment problem cited, what it showed, and why that implies the
answer) "can return 75% of missed points on a question" (quiz paper, page 1; see [course logistics](course-logistics.md#quizzes)).

Unless a question says otherwise, every run is the default [d8 model](d8-model-organism.md) at 614.4M tokens, which is 9,375 updates, with
AdamW, peak learning rate .003, linear decay after a 1% warmup (93 updates), weight decay 0.1 on the hidden and readout matrices only,
and seed 42. The paper gives the seed-to-seed noise in the final validation loss as about .003. Three conventions come from the
assignment (quiz paper, page 1):

- A **wsdX** schedule holds the peak learning rate and then decays linearly to zero over the final fraction X of training; `wsd0.2`
  decays from update 7,500.
- The **regret** of a run is its validation loss minus the control run's at the same update.
- **Sharpness** $\lambda_{\max}$ is the top eigenvalue of the loss's Hessian, measured on a held-out probe of 64 sequences. The
  [edge of stability](edge-of-stability.md) is where $\eta\lambda_{\max}$, with $\eta$ the learning rate, reaches 2.

The answer slides show the quiz's key runs at seed 42 and, for most questions, reruns at seeds 43 and 44. Slides headed "A3" show results
from Assignment 3 itself.

## Q1: Basins

**The question, part (a)** (12 points, "Easy"). In Assignment 3's forked-run sweep, a run trains at a constant learning rate of .003 for a
shared prefix of $x$ updates, then two branches continue for $y$ more updates with different data orders. Three losses are compared:
*Best*, the better branch; *Ens*, the ensemble that averages the two branches' predictions; and *Avg*, the single model whose weights are
the average of the two. The whole sweep is repeated at **.01** instead of .003. For three cells, (i) $x$ = 100, $y$ = 50, (ii) $x$ = 100,
$y$ = 250 and (iii) $x$ = 250, $y$ = 250, which ordering, lowest first, comes out at .01? At .003 they were Avg = Ens < Best, then
Ens < Avg < Best twice (quiz paper, Q1; slide 2). The five options are Avg < Ens < Best, Avg = Ens < Best, Ens < Avg < Best,
Ens < Best < Avg and Ens < Avg = Best, numbered 1 to 5.

**What the assignment showed.** Over the full grid of prefixes and branch lengths, the ensemble is always at least as good as the mean of
the two endpoints, by about 0.04 to 0.11. The weight average beats the endpoints almost everywhere, except in one corner: short prefixes
($x$ ≤ 100) with long branches ($y$ = 500), and no prefix at all with $y$ = 250, where there is a barrier of up to 0.66 (slide 3; see
[weight averaging and basins](weight-averaging-and-basins.md)). In Hashimoto's words, "ensemble is always equal or better compared to the
loss average," and "if you didn't train for long enough with a shared amount, then you can't just average your weights" (≈0:06).

![Slide 3 — Evidence from A3](../raw/images/09-optimization-loss-landscapes-quiz/slide-3.jpg)

*Slide 3 — Assignment 3's grid at learning rate .003: in the right-hand panel, every cell is ticked (no barrier) except the top-left corner of short shared prefixes and long branches. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/optimization2_answer_slides.pdf)*

**Answer (a): options 2, 4, 3.** Cells (i) and (iii) keep their orderings, and cell (ii) flips to Ens < Best < Avg: the average is now
about .04 to .06 *worse* than the better branch (slide 4; solutions, Q1).

| Cell | Avg − Best at .003 | Avg − Best at .01 | Avg − Ens at .01 | Key |
| --- | --- | --- | --- | --- |
| (i) $x$ = 100, $y$ = 50 | −.086 / −.088 | −.091 / −.086 | −.004 / .000 | 2 |
| (ii) $x$ = 100, $y$ = 250 | −.043 / −.037 | +.044 / +.057 | +.136 / +.159 | 4 |
| (iii) $x$ = 250, $y$ = 250 | −.075 / −.076 | −.045 / −.059 | +.041 / +.033 | 3 |

(Seeds 42 / 43, from the solutions.)

![Slide 4 — Answer (2, 4, 3)](../raw/images/09-optimization-loss-landscapes-quiz/slide-4.jpg)

*Slide 4 — Avg − Best (left) and Avg − Ens (right) at .003 (grey) and .01 (blue): only cell (ii) at .01 crosses above zero on the left, where averaging loses to the better branch. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/optimization2_answer_slides.pdf)*

**Why.** Cell (i) is short: "there's not much of a change that can happen," and the prefix is long relative to the branches. Cell (iii)
has a long prefix. Cell (ii) is "the closest to the barrier", and a higher learning rate raises the barrier between the two branches
(≈0:54–1:39). The solutions put it in numbers: at .01 the branches take 3.3 times larger steps, so two data orders separate faster, and
the barrier that at .003 appeared only for $x$ ≤ 100 with $y$ = 500 now appears already at (100, 250). Inside the connected region nothing
changes except that the ensemble's lead over the average widens. Slide 5 cites a paper with a similar finding, Altıntaş et al.,
"Disentangling Linear Mode Connectivity" (arXiv 2312.09832): in a small MLP, raising Adam's learning rate gave error barriers of about 2.9%,
against at most 0.23% in the other optimization setups shown.

**The question, part (b)** (8 points). Now the second run forks from a **full** default run (linear decay to zero) at update
$x$ = 0, 100, 250, 1,000 or 4,000, and trains the remaining $9{,}375 - x$ updates on a different data order. With

$$D(x) = L(\text{Avg}) - \min(L_1, L_2),$$

the weight average's loss minus the better run's, which sketch of $D$ against $x$ matches: 1. a cliff, 2. falls steadily, 3. large until
about 1,000 then drops, or 4. below zero from 250 on? (quiz paper, Q1; slide 6)

![Slide 6 — Question 1b](../raw/images/09-optimization-loss-landscapes-quiz/slide-6.jpg)

*Slide 6 — the four sketches of D against the fork point, on a log scale that is linear near zero. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/optimization2_answer_slides.pdf)*

**Answer (b): option 2, falls steadily.** $D$ is about 2.6 to 2.8 with no shared training, .82 to .92 at 100, .36 at 250, still .057 at
1,000, and −.004, a tie, at 4,000 (slide 7; solutions, Q1).

![Slide 7 — Q1b](../raw/images/09-optimization-loss-landscapes-quiz/slide-7.jpg)

*Slide 7 — left, two full runs from the same initialization drift apart throughout training; middle, the final D falls steadily with the fork point and only reaches zero at 4,000. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/optimization2_answer_slides.pdf)*

**Why.** Options 1 and 3 are "a little bit implausible" because the fork points are small next to the 9,000 updates that follow: "the x
range isn't that big" (≈2:30; slide 7: "Not cliff: all fork points are small relative to the rest of the run (9k vs up to 4k)"). Between
options 2 and 4, the run decays linearly, "and if we're doing linear decay, then we might not expect a huge win just from averaging"
(≈2:30–3:15). The solutions add that the decay to zero has already removed the noise across the valley that averaging cancels at a
constant learning rate (see [the river valley](river-valley.md)), and that even two full runs from the *same* initialization end in
different basins: their midpoint has the loss the runs had after about 50 updates. Weight matching, which permutes about 80% of one run's
MLP units to line up with the other's, barely helps, because the two runs' units are nearly uncorrelated: they "learned different features
rather than the same features in a different order" (solutions, Q1).

## Q2: Fixing a mis-set peak learning rate mid-run

**The question, part (a)** (10 points, "Hard"). A `wsd0.2` run, whose correct peak learning rate .003 ends at loss 2.935, is launched at
**.012, four times too high**. At update 3,750 the mistake is caught and the rate set to .003 for the rest of training, with the same
cooldown. Is the fixed run ahead (lower by more than .005), level or behind the correct run at update 5,000, and at the end? The five
sketches are: behind, behind; ahead, ahead or level; ahead, behind; level, behind; behind, level or ahead (quiz paper, Q2; slide 8). This
is a practical situation: "if you're doing a really big run, you're like, oh, I set my learning rate wrong" (≈3:15).

![Slide 8 — Q2a](../raw/images/09-optimization-loss-landscapes-quiz/slide-8.jpg)

*Slide 8 — the schedule (top) and the five sketches of the fixed run minus the correct run (bottom). [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/optimization2_answer_slides.pdf)*

**What the assignment showed.** In Assignment 3's dip-and-rewarm experiments, lowering the learning rate for a while gives a large
temporary gain, and returning it to the peak leaves the run *behind* the control, a deficit that decays slowly (slide 9). The slide's
rule of thumb: "an LR change leaves a transient that goes away on the WD timescale", which is $1/(\eta \cdot \text{wd}) = 1/(.003 \times .1)$,
about 3,333 updates. Hashimoto links this to "the learning rate times weight decay, this timescale of the optimizer" (≈4:01; see
[weight decay and the effective learning rate](weight-decay-and-effective-learning-rate.md)).

![Slide 9 — A3 information](../raw/images/09-optimization-loss-landscapes-quiz/slide-9.jpg)

*Slide 9 — Assignment 3's dips: each dip in the learning rate (left) gives a deep temporary gain and then an overshoot above the control that fades slowly (right). [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/optimization2_answer_slides.pdf)*

**Answer (a): option 3, ahead, then behind.** At update 5,000 the fixed run is about .022 *below* the correct run; at the end it is about
.035 above it (slide 10; solutions, Q2).

![Slide 10 — Q2 Answer](../raw/images/09-optimization-loss-landscapes-quiz/slide-10.jpg)

*Slide 10 — the fixed run minus the correct run: about .03 behind just after the fix, about .022 ahead at 5,000, back level near 7,000 and about .034 behind by the end. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/optimization2_answer_slides.pdf)*

**Why.** The surprise is that it gets ahead at all. The high learning rate made the weights larger: the root mean square of a layer-3 MLP
matrix is .228 against .111 at the fix, and still 1.22 times the correct run's at the start of the cooldown (slide 11). Because RMSNorm
makes the loss blind to the size of the weights, the same step is a smaller *relative* step on larger weights, so after the fix the
effective learning rate is lower than in the correct run: "what the model is actually kind of perceiving is that this is actually a
cooldown period of a kind" (≈4:49–5:34; slide 11: "as if we're 'cooling down early'"). That implicit cooldown pays off for a while. But
weight decay shrinks the weights back only on the ~3,300-update timescale, so until then the run makes less progress along the river, and
the real cooldown at the end exposes the deficit (solutions, Q2). The solutions draw the practical moral: "A short LR sweep without a
cooldown would rank this run as better than the correct one." Slide 11 also cites the equilibrium weight norm $\sqrt{\eta C/(2\lambda)}$
from a paper by "Konsson et al" (arXiv 2305.17212, as printed), in which a higher learning rate $\eta$ gives a larger norm.

**The question, part (b)** (10 points). Now the run is launched at **.00075, four times too low**, and fixed at 20%, 40% or 60% of
training (updates 1,875, 3,750 or 5,625), or left alone. Rank the four by final loss (quiz paper, Q2; slide 12).

![Slide 12 — Q2b](../raw/images/09-optimization-loss-landscapes-quiz/slide-12.jpg)

*Slide 12 — the four too-low runs: fixed at 1,875, 3,750 or 5,625, or left alone at .00075. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/optimization2_answer_slides.pdf)*

**Answer (b): option 2, 20% < 40% < left alone < 60%.** The final losses are 2.939, 2.953, 2.964 and 2.976 (slide 13). Fixing late is
worse than not fixing at all.

![Slide 13 — Answer / rationale:](../raw/images/09-optimization-loss-landscapes-quiz/slide-13.jpg)

*Slide 13 — final loss: fixing at 20% is nearly as good as the correct run's 2.935, but fixing at 60% is worse than leaving the low rate alone. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/optimization2_answer_slides.pdf)*

**Why.** A run needs both a high learning rate, to make progress, and a low one, to anneal (slide 13). Raising the rate at 60% leaves less
than 2,000 updates before the cooldown, well within the ~3,000-update transient, "so this transient is going to affect you all the way to
the end" (≈7:10). The solutions do the arithmetic: treat the too-low phase as one long dip to 0.25 times the peak, which removes about
4,180 updates' worth of peak learning rate by update 5,625. Assignment 3's "dip law" charges about $4 \times 10^{-5}$ in loss per update
removed, so the raise costs about .17 at first; this decays by $e^{-1{,}875/3{,}000} \approx .54$ before the cooldown, and about half of the
rest survives it, leaving about +.05 over the correct run, worse than the run left alone (+.028). The same estimate gives +.017 for the fix
at 3,750 (measured +.017 to +.018) and +.005 at 1,875 (measured +.003 to +.004). The run left alone pays no rewarm transient and "keeps its
low-LR valley position" (solutions, Q2).

## Q3: Weight averaging with an EMA

**The question, part (a)** (10 points, "Medium"). In Assignment 3 an exponential moving average (EMA) of the weights, with decay .999 (a
window of about 1,000 updates), was evaluated alongside the raw weights. It "helps a lot at constant LR and slightly hurts at the end of
schedules that decay to zero": at a constant .003 the final loss is 3.099 raw and 2.973 for the EMA (quiz paper, Q3). The constant-rate run
is repeated at .0015 and .006. How do the three EMA losses rank: lowest rate best, .003 best, highest rate best, or all within .005?

**What the assignment showed.** At a constant rate, the EMA closes about 73% of the gap to linear decay; under a decay to zero, it only
slightly hurts at the very end (slide 15). It "is closing some of the gap to linear" (≈7:59).

![Slide 15 — A3 data](../raw/images/09-optimization-loss-landscapes-quiz/slide-15.jpg)

*Slide 15 — Assignment 3's EMA runs: on the right, the constant-rate run's raw weights end about 0.17 behind linear decay, its EMAs only about 0.05 to 0.07 behind. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/optimization2_answer_slides.pdf)*

**Answer (a): option 1, $L_{.0015} \lt L_{.003} \lt L_{.006}$.** The EMA losses are 2.961, 2.973 and 3.029 (slide 16).

![Slide 16 — Q3 answer](../raw/images/09-optimization-loss-landscapes-quiz/slide-16.jpg)

*Slide 16 — at a constant rate, both the raw weights (grey) and the EMA (blue) do best at the lowest peak, .0015. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/optimization2_answer_slides.pdf)*

**Why.** "Constant learning rates for these are generally just too high. And so EMA should help. But does it help in a way that it shifts
us past the optimal learning rate? Not enough" (≈8:46). The EMA's gain does grow with the rate, .098, .126 and .156, but not enough to
reverse the raw ordering (solutions, Q3). Slide 17 shows a published comparison (Hägele et al., "Scaling Laws and Compute-Optimal Training
Beyond Fixed Training Durations"): averaging the weights of a constant-rate run improves it a lot, "but a gap to the cooldown remains"
(≈8:46).

![Slide 17 — Some refs to the literature](../raw/images/09-optimization-loss-landscapes-quiz/slide-17.jpg)

*Slide 17 — from Hägele et al.: weight averaging of a constant-rate run (yellow) is far better than the raw run (blue), but a short cooldown (light blue branches) is better still. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/optimization2_answer_slides.pdf)*

**The question, part (b)** (10 points). A `wsd0.5` run (constant, then a linear decay to zero over the second half, from update 4,688)
with the same EMA. When does the EMA's loss minus the raw loss become positive for good: at the start of the cooldown, around its middle,
late in it (learning rate below .15 times the peak), or never? (quiz paper, Q3; slide 18)

![Slide 18 — Part b](../raw/images/09-optimization-loss-landscapes-quiz/slide-18.jpg)

*Slide 18 — the four sketches: the EMA stops helping at the start of the cooldown, in its middle, near its end, or never. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/optimization2_answer_slides.pdf)*

**Answer (b): option 3, late in the cooldown.** The EMA's lead, about .09 when the cooldown starts, shrinks steadily, and the difference
crosses zero at update 9,024 in both seeds, when the learning rate is .075 times the peak. At .15 times the peak (update 8,672) the EMA is
still ahead by about .008 (slide 19; solutions, Q3). Options 2 and 4 earned half credit (solutions, answer sheet).

![Slide 19 — Part b answer](../raw/images/09-optimization-loss-landscapes-quiz/slide-19.jpg)

*Slide 19 — the EMA minus the raw weights in the wsd0.5 run: ahead by about 0.09 when the cooldown starts, it crosses zero only at update 9,024. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/optimization2_answer_slides.pdf)*

**Why.** "EMA is actually quite competitive all the way towards the end, and only once the cooldown almost completely ends does EMA do
worse" (≈9:33). The EMA wins while averaging out the noise of a large learning rate is worth more than its lag behind the current weights,
and that holds until the rate is very small (solutions, Q3). Still, "decay is generally more effective than EMA" (slide 19).

## Q4: Dips and rewarms

**The question, part (a)** (10 points, "Medium"). In Assignment 3, a *dip* multiplies the `wsd0.2` control's learning rate by a factor that
falls linearly to a floor and comes back; the starter dip runs from 40% to 50% of training with a floor of 0.1 at 45%. The new dip is
**shallow and long**, from 35% to 55% with a floor of 0.55, and removes the same area of learning rate, 422 updates' worth of the peak.
Which sketch matches the two dips' regret curves: a smaller trough with a clearly smaller overshoot, a smaller trough with about the same
overshoot (within a factor of 1.5), the same trough and overshoot, or a smaller trough with a clearly larger overshoot? (quiz paper, Q4;
slide 20)

![Slide 20 — Q4](../raw/images/09-optimization-loss-landscapes-quiz/slide-20.jpg)

*Slide 20 — the two dips, deep and short against shallow and long, with the same area, and the four sketches of their regret. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/optimization2_answer_slides.pdf)*

**Answer (a): option 2, smaller trough, about the same overshoot.** The deep dip's trough is about −.117 and the shallow one's about −.070;
their mean overshoots over updates 5,300 to 7,400 are about +.010 and +.012, a ratio of 1.1 to 1.3 (slide 21; solutions, Q4).

![Slide 21 — Q4 answer](../raw/images/09-optimization-loss-landscapes-quiz/slide-21.jpg)

*Slide 21 — regret against the control: the deep dip (blue) falls much further than the shallow one (orange), but after the dips the two overshoots lie on top of each other. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/optimization2_answer_slides.pdf)*

**Why.** Two quantities with two different causes. "The valley is being controlled by the transient, the depth of your learning rate
cut", while "the terminal convergence of this thing is being controlled by the area underneath the learning rate" (≈10:18–11:07). Both dips
remove the same area, so they pay about the same overshoot; the deep dip reaches further down the valley walls, so its trough is deeper
(slide 21; solutions, Q4). Assignment 3 fits the overshoot as about $4 \times 10^{-5}$ in loss per update of peak learning rate removed,
decaying on the weight-decay timescale of about 3,000 updates (solutions, Q4). Slide 22 cites a published law in the same spirit (Tissue et
al., "Scaling Law with Learning Rate Annealing", arXiv 2408.11029), which predicts the loss at step $s$ from two quantities, the area
$S_1 = \sum_{i=1}^{s} \eta_i$ under the learning-rate curve and an annealing term $S_2$:

$$L(s) = L_0 + A \cdot S_1^{-\alpha} - C \cdot S_2$$

where $\eta_i$ is the learning rate at step $i$ and $L_0$, $A$, $C$ and $\alpha$ are fitted positive constants (slide 22). Hashimoto
mentions "some pretty interesting exotic scaling laws" of this kind (≈11:52).

![Slide 22 — Some interesting stuff from the literature](../raw/images/09-optimization-loss-landscapes-quiz/slide-22.jpg)

*Slide 22 — from Tissue et al.: the loss law, and its prediction (dashed) following the measured loss (dots) through repeated cycles of a cyclic learning rate. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/optimization2_answer_slides.pdf)*

**The question, part (b)** (10 points). Two runs on the control both cool linearly to zero between 30% and 40% of training. Run A then
jumps straight back to .003; run B warms back up linearly between 40% and 60%. Which interval contains $L_A - L_B$: below −.005, within
±.005, or above .005? (quiz paper, Q4; slide 23)

![Slide 23 — Part b](../raw/images/09-optimization-loss-landscapes-quiz/slide-23.jpg)

*Slide 23 — the two rewarms after the same cooldown: an instant jump (A, solid) and a 20% ramp (B, dashed). [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/optimization2_answer_slides.pdf)*

**Answer (b): option 1, the instant rewarm is better.** Run A ends about +.004 above the control and run B about +.015, so $L_A - L_B$ is
about −.010 (slide 24; solutions, Q4).

![Slide 24 — Part b answer](../raw/images/09-optimization-loss-landscapes-quiz/slide-24.jpg)

*Slide 24 — regret after the rewarm: the gradual ramp (orange) climbs to about 0.04 and is still about 0.015 behind at the end, against about 0.004 for the instant jump (blue). [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/optimization2_answer_slides.pdf)*

**Why.** The tuned run for this class "is basically up and then horizontal and then down", and both runs remove useful steps at a high
learning rate. "We're undertraining whenever we do this. And the area removed is basically the amount of penalty that we expect" (≈12:37).
Run B's ramp removes extra area, about 938 updates' worth of the peak, and the same dip law predicts about .011 of lasting cost, close to the
measured .010 (solutions, Q4). "The lesson across both the previous question and this one is we should think about area removed as being a
very important ingredient" (≈12:37). Hashimoto adds that rewarming will come back later "in the context of adaptation and generalization",
in a setting with very different dynamics (≈13:25).

## Q5: Full-batch gradient descent at the edge

**The question, part (a)** (10 points, "Medium"). Assignment 3's full-batch runs train by plain gradient descent on the first $N$ training
sequences for 1,500 updates, measuring $\lambda_{\max}$ every 25 updates. In the clean case ($N$ = 32, $\eta$ = .01), $\eta\lambda_{\max}$
first exceeds 2 at update 375. Now $N$ = **256** and $\eta$ = **0.2**. From update 100 until the training loss falls below 1, which
interval contains the median of $\eta\lambda_{\max}$: below 2.2, [2.2, 3), [3, 6), 6 or more, or does the run diverge? (quiz paper, Q5)

**What the assignment showed.** The assignment's runs are "EoS-like, but not quite": sharpness climbs past $2/\eta$ and stays above it,
by more at a higher learning rate, and then, as the few training sequences are memorized, "eventually falls off the edge" (slide 26).
"The fall back down past the edge is dependent on the size of your data set. The bigger the data set, the slower you're going to overfit"
(≈14:10–14:56). The original Edge of Stability paper shows the same deviation with cross-entropy losses: sharpness wanders somewhat above
its threshold rather than sitting on it (slide 27, ≈14:56).

![Slide 26 — Evidence from assignment](../raw/images/09-optimization-loss-landscapes-quiz/slide-26.jpg)

*Slide 26 — Assignment 3's full-batch runs: sharpness rises past each run's 2/η line (dashed) and later falls away as the training loss approaches zero. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/optimization2_answer_slides.pdf)*

![Slide 27 — Related stuff](../raw/images/09-optimization-loss-landscapes-quiz/slide-27.jpg)

*Slide 27 — from Cohen et al., the Edge of Stability paper: with cross-entropy loss, each run's sharpness reaches its threshold (dashed) and then hovers near or above it. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/optimization2_answer_slides.pdf)*

**Answer (a): option 3, [3, 6).** The median is 4.66 and 4.63 at seeds 42 and 43; the run never diverges (slide 28; solutions, Q5).
Options 2 and 4 earned half credit.

![Slide 28 — Answer/rationale](../raw/images/09-optimization-loss-landscapes-quiz/slide-28.jpg)

*Slide 28 — at η = 0.2 with 256 sequences, ηλmax spikes to about 10 early and then spends most of the run between 3 and 6, well above 2. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/optimization2_answer_slides.pdf)*

**Why.** Two factors interact. "The higher learning rates basically push your overshoot higher", and with $N$ = 256 the run is slow to
memorize its data, so "we stay for quite a long time in this band between 3 to 6" (≈15:44). The solutions extrapolate: in Assignment 3 the
median rose from about 2.6 at $\eta$ = .01 to 2.9 at .02 and 3.3 at .03, roughly +.4 to +.5 per doubling, and 0.2 is 2.7 doublings past
.03, which gives about 4.5. A run above the edge sheds sharpness rather than diverging, and "the value 2 is exact only for a quadratic"
(solutions, Q5).

**The question, part (b)** (10 points). The clean case at depths 4 and 16 (width 512), beside the standard depth 8. With $t_L$ the first
update at which $\eta\lambda_{\max} \gt 2$ at depth $L$, which ranking holds: $t_4 \lt t_8 \lt t_{16}$, all within 20%, $t_{16} \lt t_8 \lt t_4$,
or $t_8$ earliest? (quiz paper, Q5)

**Answer (b): option 3, $t_{16} \lt t_8 \lt t_4$.** Depth 16 crosses at update 225, depth 8 at 375 and depth 4 at 575 (slide 30).

![Slide 30 — Part b answer](../raw/images/09-optimization-loss-landscapes-quiz/slide-30.jpg)

*Slide 30 — ηλmax against update at three depths: the deeper the network, the sooner it crosses 2 and the higher it peaks. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/optimization2_answer_slides.pdf)*

**Why.** "The deeper the network, the faster you hit the edge of stability." The original paper reports it too: progressive sharpening is
stronger for deeper networks than for shallower ones, as well as for narrower networks and larger datasets (slide 31, ≈16:29), "although
that is not how I would expect you to know this result" (≈16:29). Part of the effect is that deeper networks train faster: "if you plot
things against training loss, you'll see that actually training loss is driving a lot of this edge of stability effects as well" (≈17:15;
slide 30). The solutions add that deeper networks also start sharper ($\lambda_{\max}$ at initialization 17, 22 and 32 for depths 4, 8 and
16), and that "the intuition that larger networks are lazier and flatter does not describe this regime" (solutions, Q5). A question from
the floor about whether shallow networks train faster follows; the captions do not make clear who says what, but the answer given is that
the loss drops faster for bigger networks, "both train and test" (≈17:15).

## Q6: Weight decay as a sharpness knob

**The question, part (a)** (10 points, "Medium"). In Assignment 3, weight decay moves $\lambda_{\max}$ at nearly fixed loss through
rescaling symmetries. The default mask decays the hidden and readout matrices, including the LM head, but not the embedding or the RMSNorm
gains; with it, weight decay 0, .1 and .3 give a final $\lambda_{\max}$ of about 2.5, 6 and 15 (quiz paper, Q6). Slide 33 adds which
direction is sharpest: with weight decay 0 the top eigenvector is mostly the RMSNorm gains (70%) and the head (24%); with .1 and .3 it is
the LM head. Now weight decay .1 is applied to **every** tensor, including the embedding and all RMSNorm gains. Which interval contains
the final $\lambda_{\max}$ divided by the default run's: below .8, [.8, 1.2), or 1.2 and above?

**Answer (a): option 1, below .8.** The ratio is .69, .67 and .72 at seeds 42, 43 and 44, at the same loss (slide 34; solutions, Q6).
Hashimoto: "our ratios are around 0.7, which falls into bucket number 1" (≈19:36).

![Slide 34 — Q6 answer and rationale](../raw/images/09-optimization-loss-landscapes-quiz/slide-34.png)

*Slide 34 — at each seed, decaying every tensor (blue) gives about 0.7 times the sharpness of the default mask (grey). [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/optimization2_answer_slides.pdf)*

**Why.** The logits depend on the LM head $W$ and the final RMSNorm gain $g$ only through their product $W \mathrm{diag}(g)$, so
$W \to W/c$, $g \to cg$ leaves the model unchanged while multiplying the head's curvature by $c^2$ (solutions, Q6). The default mask decays
$W$ but not $g$, which pushes the pair along this symmetry: "You're shoving constants into the RMSNorm. And by moving constants into the
RMSNorm, you're making the whole network much sharper" (≈18:01). Decay the gains as well and that push is gone: "we can no longer play
this reparameterization game where the RMSNorm gains are soaking up these constants", so "the sharpness has to go back down" (≈18:48;
slide 34). This is a concrete case of the point on [flat minima and SAM](flat-minima-and-sam.md#the-evidence) that sharpness depends on
how the weights are parametrized.

**The question, part (b)** (10 points). The default mask, with learning rate $\eta$ and weight decay $w$ changed together at the default
product $\eta w = 3 \times 10^{-4}$: run S at (.001, .3), the default at (.003, .1), run T at (.01, .03). How do their final sharpnesses
rank: all within 20%, $\lambda_S \gt \lambda_{\text{def}} \gt \lambda_T$, the reverse, or the default highest? (quiz paper, Q6)

**Answer (b): option 2, $\lambda_S \gt \lambda_{\text{def}} \gt \lambda_T$**, about 11.5, 6.0 and 3.0 (slide 36).

![Slide 36 — Part b answer](../raw/images/09-optimization-loss-landscapes-quiz/slide-36.jpg)

*Slide 36 — three runs with the same product of learning rate and weight decay: sharpness 11.5, 6.0 and 3.0, highest where the weight decay is highest. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/optimization2_answer_slides.pdf)*

**Why.** "This is not a trick question." The product of learning rate and weight decay "is very useful for optimization, but for
sharpness, weight decay alone is kind of going to be the determinative factor"; the product "is just a little distractor in a sense"
(≈19:36–20:22). The solutions note that both changes in S push sharpness up: more weight decay sharpens the head along the symmetry, and a
lower learning rate tolerates more curvature, since the [edge of stability](edge-of-stability.md) sits near $2/\eta$. The product "sets the
timescale on which weight decay forgets, not where the run sits on the symmetry orbit", and the split matters for the loss too: S ends at
a probe loss of about 2.967 and T at about 2.99, against 2.947 for the default (solutions, Q6). Compare
[Quiz 2](06-optimization-hyperparameter-invariants-quiz.md#q2-predicting-loss-under-joint-lr-and-wd-changes), where the same product was
the right thing to hold fixed for the *loss*.

## Q7: Training in the top subspace

**The question** (10 points, "Hard"). In Assignment 3, continuing from an SGD-with-momentum (SGDM) checkpoint at 100M tokens, removing the
part of each update that lies in the top-10 eigenspace of the Hessian costs nothing over 300 steps, while keeping *only* that part makes
no progress (quiz paper, Q7; slide 38). Now the keep-only experiment runs from an **AdamW** checkpoint, and the minibatch gradient is
projected onto the top-10 eigenspace **before AdamW sees it**, with AdamW's moment estimates carried over from the checkpoint. Which
interval contains the change in validation loss after 300 steps: below −.05, within ±.05, [.05, .3), or .3 and above?

In the assignment, "we projected the updates into that space"; here "we're going to project the gradients into this space and then run
Adam", which "turns out to be, of course, quite an important change" (≈21:09).

![Slide 38 — Assignment data](../raw/images/09-optimization-loss-landscapes-quiz/slide-38.jpg)

*Slide 38 — Assignment 3's SGDM continuations: the runs with the top directions removed (green and others) keep descending like the full run (blue), while the top-only run (grey) does not. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/optimization2_answer_slides.pdf)*

The slide's summary is that the top 10 directions "are very small, so using just them does nothing" (slide 38). On its own chart the
top-only run at the base learning rate actually gets slightly worse, by about 0.1 in validation loss over 300 steps, while at a reduced
learning rate it stays level (slide 38; an observation, not stated on the slide).

**Answer: option 4, .3 or more.** The validation loss goes from 3.32 to 6.86, peaking near 7.7 along the way; at seed 43 it goes from 3.33
to 5.49. The full gradient takes it to 3.28 (slide 39; solutions, Q7). "You will then get validation loss that goes up to 7. That is a
very bad place to be" (≈21:57–22:43).

![Slide 39 — Answer and rationale](../raw/images/09-optimization-loss-landscapes-quiz/slide-39.jpg)

*Slide 39 — AdamW fed only the top-10 component of the gradient (orange) blows up from 3.32 to 6.86, while the full gradient (grey) keeps improving slightly. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/optimization2_answer_slides.pdf)*

**Why.** Put two facts together. From the assignment, the top-10 directions carry little of the gradient and little useful descent. And
Adam "doesn't care what the scale of the thing you're shoving into it is. It will divide it by the second-moment normalizer and make it
basically unit-sized" (≈21:57). The solutions give the mechanism: the carried-over second moment is rebuilt from the projected gradient,
only 2% to 10% of the full gradient's squared norm, within a few dozen steps (since $\beta_2$ = .95), so every coordinate soon takes a
full-size step again, and the signs of those steps are no longer confined to the top subspace: "large motion in no useful direction"
(solutions, Q7; see [adaptive step sizes](adaptive-step-sizes.md)). A participant offers another intuition: the top eigenvalues are the
highest-curvature directions, which in the [river valley](river-valley.md) picture are the oscillating ones, so "if you want to only make
progress along the river, you only care about the low curvature direction"; Hashimoto agrees (≈22:43).

The review ends with "We'll grade all of them and get them back to you quick" (≈22:43).

## All answers at a glance

| Question | Answer | Measured value (seed 42 unless stated) | Slide |
| --- | --- | --- | --- |
| Q1(a) orderings of cells (i), (ii), (iii) at .01 | 2, 4, 3 | Avg − Best −.091, +.044, −.045 | 4 |
| Q1(b) $D(x)$ against the fork point | 2, falls steadily | 2.56, .82, .36, .057, −.004 | 7 |
| Q2(a) .012 fixed at 3,750, at 5,000 and at the end | 3, ahead, behind | −.022 at 5,000; +.034 at the end | 10 |
| Q2(b) .00075 fixed at 20%, 40%, 60% or left alone | 2, 20% < 40% < alone < 60% | 2.939, 2.953, 2.964, 2.976 | 13 |
| Q3(a) EMA losses at constant .0015, .003, .006 | 1, lowest rate best | 2.961, 2.973, 3.029 | 16 |
| Q3(b) EMA worse for good in wsd0.5 | 3, late in the cooldown | from update 9,024 (LR .075× peak) | 19 |
| Q4(a) shallow, long dip against the starter dip | 2, smaller trough, same overshoot | troughs −.070 and −.117 | 21 |
| Q4(b) $L_A - L_B$, instant against gradual rewarm | 1, below −.005 | −.010 | 24 |
| Q5(a) median $\eta\lambda_{\max}$ at $N$ = 256, $\eta$ = 0.2 | 3, [3, 6) | 4.66 | 28 |
| Q5(b) first crossing by depth | 3, $t_{16} \lt t_8 \lt t_4$ | 225, 375, 575 | 30 |
| Q6(a) $\lambda_{\max}$ ratio, every tensor decayed | 1, below .8 | .69 (.67, .72) | 34 |
| Q6(b) S, default, T at the same $\eta w$ | 2, $\lambda_S \gt \lambda_{\text{def}} \gt \lambda_T$ | 11.5, 6.0, 3.0 | 36 |
| Q7 AdamW fed the top-10 component | 4, .3 or more | +3.54 (3.32 to 6.86) | 39 |

## Related pages

[Quiz 2 review](06-optimization-hyperparameter-invariants-quiz.md) · [Lecture 5](07-loss-landscapes-basins-river-valleys-saddle-points.md) ·
[Lecture 6](08-sharpness-edge-of-stability-flat-minima.md) · [Weight averaging and basins](weight-averaging-and-basins.md) ·
[The river valley](river-valley.md) · [Warmup and learning-rate schedules](warmup-and-schedules.md) ·
[Edge of stability](edge-of-stability.md) · [Weight decay and the effective learning rate](weight-decay-and-effective-learning-rate.md) ·
[Flat minima and SAM](flat-minima-and-sam.md) · [Adaptive step sizes](adaptive-step-sizes.md) · [Course logistics](course-logistics.md)
