---
title: "Quiz 3 review — Optimization Loss Landscapes Predictions (answer slides)"
lecture: "Quiz 3 (Optimization 2) review; the video's title calls it the Quiz 2 review"
catalog_position: 9
slides: 39
source_pdf: https://deep-learning-alchemy.github.io/assets/quizzes/optimization2_answer_slides.pdf
quiz_paper: https://deep-learning-alchemy.github.io/assets/quizzes/optimization2_prediction_quiz.pdf (its text, and that of the official solutions, is in ../quizzes/09-optimization2-quiz.md)
numbering: "the deck prints no slide numbers (slide_number_map.py finds none, and none is visible on the pages); slide N = PDF page N (1-39)"
provenance: "Claude Opus 5.6 rendered every page at 1400px and viewed all 39, with the embedded charts of slides 3, 15, 26 and 38 at full resolution. Its safeguards then flagged the session with the category [frontier_llm], and Claude Opus 5.5 continued the same session (see BUILD_LOG.md, run 8): it wrote this file from those views, taking exact values from the official solutions where they print them. No separate figure audit was run. Values not printed on a chart are read by eye and approximate."
images: "27 slides are rendered and shown under their headings (3, 4, 6-10, 12, 13, 15-24, 26-28, 30, 34, 36, 38, 39). Not rendered: the title (1); slides that only paste in question text from the paper (2, 14, 25, 29, 32, 35, 37), whose text is below and in the quiz file; slide 5 (a paper's abstract and a table), slide 11 (a table and an equation) and slide 33 (a table), transcribed exactly below; and slide 31, a paragraph of a paper, quoted below."
---

# Quiz 3 review — Optimization Loss Landscapes Predictions: slide-by-slide

Text and figures of the answer slides for the Stanford CS312 "Deep Learning Alchemy" (Fall 2026) quiz on the Optimization 2 unit, the
course's third outcome-prediction quiz, presented in the ninth recording of the catalog. The deck's title slide calls it "Quiz 3
solutions", the quiz paper "Outcome Prediction Quiz: Optimization 2" and the course site "Quiz: Optimization 2"; the video's title calls
it a "Quiz 2 Review". Cite these as "slide N", which is PDF page N. Charts are described in prose, since the KB is read as text. Printed
typos are kept as printed. Values read by eye from charts are approximate.

The questions are on the quiz paper, and the course also published official written solutions with tables of the measured values; both
are transcribed in [the quiz file](../quizzes/09-optimization2-quiz.md). Most answer slides paste in the question as it appears on the
paper; its text is given here too, so that each slide stands on its own.

Companion pages: [wiki page for this review](../../wiki/09-optimization-loss-landscapes-quiz.md) ·
[transcript](../transcripts/09-optimization-loss-landscapes-quiz.md)

**Where the data comes from.** Slides headed "Evidence from A3", "A3 information", "A3 data" or "Assignment data" show results from
Assignment 3 (Optimization 2). Slides headed "Answer" show the quiz's key runs (seed 42) and, where marked, reruns at seeds 43 and 44.
Five slides reproduce pages of published papers (5, 17, 22, 27, 31) and one an equation from a paper (11).

## Contents

| Slides | Section |
| ------ | ------- |
| 1 | Title |
| 2–7 | Question 1: basins (weight averaging and ensembling of forked runs) |
| 8–13 | Question 2: fixing a mis-set peak learning rate mid-run |
| 14–19 | Question 3: weight averaging with an EMA |
| 20–24 | Question 4: dips and rewarms |
| 25–31 | Question 5: full-batch gradient descent at the edge of stability |
| 32–36 | Question 6: weight decay as a sharpness knob |
| 37–39 | Question 7: training in the top Hessian subspace |

---

## Slide 1 — Quiz 3 solutions

Quiz 3 solutions

OPTIMIZATION 2

CS312

Tatsu H

## Slide 2 — Question 1a:

**A minor variation on the 'mode connectivity' grid – slightly higher LR than A3**

Pasted from the quiz paper (Q1):

> **From the assignment (reference only).** Recall the forked-run sweep of Problem 1: the default recipe trains a LM at a constant LR of
> .003 after the warmup. A shared prefix trains for $x$ updates from model seed 42, then two branches continue for $y$ more updates with
> different data orders (`batch_order_seed` 1 and 2). For each cell we compare three validation losses: *Best*, the better of the two
> final losses; *Ens*, the 0.5/0.5 prediction ensemble of the two endpoints; and *Avg*, the 0.5/0.5 weight average.
>
> **(a) Average, ensemble, or neither, at a higher LR (12 points, 4 per cell).**
>
> **This question changes.** The whole sweep (prefix and both branches) is repeated at a constant LR of **.01** instead of .003, with the
> same warmup, model seed and data orders.
>
> At LR .003 (Problem 1's grid) the three cells below came out as shown. For each cell, which ordering, lowest (best) first, do you
> predict at LR .01? Two losses count as equal (=) when within .01.
>
> | Cell | $x$ | $y$ | At LR .003 |
> | --- | --- | --- | --- |
> | (i) | 100 | 50 | Avg = Ens < Best |
> | (ii) | 100 | 250 | Ens < Avg < Best |
> | (iii) | 250 | 250 | Ens < Avg < Best |
>
> 1. Avg < Ens < Best · 2. Avg = Ens < Best · 3. Ens < Avg < Best · 4. Ens < Best < Avg · 5. Ens < Avg = Best

## Slide 3 — Evidence from A3

![Slide 3 — Evidence from A3](../images/09-optimization-loss-landscapes-quiz/slide-3.jpg)

Our findings from the A3 grid

**Figure**, "a3-mode-connectivity: validation loss (✓ = B ≤ 0.01)": four heatmaps, each with "shared prefix x (updates)" 0, 50, 100,
250, 500, 1000 across and "branch length y (updates)" 25, 50, 100, 250, 500 up. Every cell prints its value:

*Mean endpoint loss* (colour scale about 3.5 to 6.4):

| $y$ \ $x$ | 0 | 50 | 100 | 250 | 500 | 1000 |
| --- | --- | --- | --- | --- | --- | --- |
| 500 | 3.751 | 3.703 | 3.657 | 3.572 | 3.487 | 3.382 |
| 250 | 4.310 | 4.146 | 3.993 | 3.747 | 3.577 | 3.425 |
| 100 | 5.034 | 4.695 | 4.468 | 3.991 | 3.663 | 3.460 |
| 50 | 5.645 | 5.044 | 4.701 | 4.145 | 3.709 | 3.475 |
| 25 | 6.445 | 5.272 | 4.821 | 4.239 | 3.729 | 3.486 |

*Ensemble loss*:

| $y$ \ $x$ | 0 | 50 | 100 | 250 | 500 | 1000 |
| --- | --- | --- | --- | --- | --- | --- |
| 500 | 3.647 | 3.600 | 3.561 | 3.484 | 3.403 | 3.304 |
| 250 | 4.201 | 4.041 | 3.885 | 3.653 | 3.493 | 3.346 |
| 100 | 4.922 | 4.593 | 4.363 | 3.889 | 3.582 | 3.386 |
| 50 | 5.573 | 4.946 | 4.593 | 4.053 | 3.626 | 3.408 |
| 25 | 6.403 | 5.189 | 4.734 | 4.152 | 3.657 | 3.428 |

*Ensemble − endpoints* (blue scale, about −0.11 to −0.05):

| $y$ \ $x$ | 0 | 50 | 100 | 250 | 500 | 1000 |
| --- | --- | --- | --- | --- | --- | --- |
| 500 | −0.104 | −0.103 | −0.097 | −0.088 | −0.084 | −0.078 |
| 250 | −0.109 | −0.106 | −0.108 | −0.093 | −0.084 | −0.079 |
| 100 | −0.112 | −0.103 | −0.105 | −0.102 | −0.082 | −0.074 |
| 50 | −0.073 | −0.097 | −0.107 | −0.093 | −0.083 | −0.067 |
| 25 | −0.042 | −0.082 | −0.087 | −0.086 | −0.072 | −0.058 |

*Barrier B(x,y)* (colour by $\log_{10}$ B; ✓ marks B ≤ 0.01):

| $y$ \ $x$ | 0 | 50 | 100 | 250 | 500 | 1000 |
| --- | --- | --- | --- | --- | --- | --- |
| 500 | 0.661 | 0.124 | 0.038 | −0.051 ✓ | −0.079 ✓ | −0.084 ✓ |
| 250 | 0.227 | 0.002 ✓ | −0.055 ✓ | −0.080 ✓ | −0.091 ✓ | −0.085 ✓ |
| 100 | −0.017 ✓ | −0.084 ✓ | −0.094 ✓ | −0.121 ✓ | −0.095 ✓ | −0.085 ✓ |
| 50 | −0.037 ✓ | −0.097 ✓ | −0.108 ✓ | −0.110 ✓ | −0.091 ✓ | −0.077 ✓ |
| 25 | −0.024 ✓ | −0.099 ✓ | −0.094 ✓ | −0.095 ✓ | −0.075 ✓ | −0.060 ✓ |

So the barrier appears only in the top-left corner: short shared prefixes ($x$ ≤ 100) with long branches ($y$ = 500), and $x$ = 0 with
$y$ = 250.

**Ensemble \*always\* better or equal to loss average**

**For relatively short prefix, average worse than best**

## Slide 4 — Answer (2, 4, 3)

![Slide 4 — Answer (2, 4, 3)](../images/09-optimization-loss-landscapes-quiz/slide-4.jpg)

Top right, the cell table and options of slide 2.

**Figure**, captioned "Negative Avg − Best: averaging beats the better endpoint. Positive Avg − Ens: the ensemble beats the average.": two
bar charts of "loss difference" for the three cells, grey bars "LR .003 (assignment)" and blue bars "LR .01 (this question)", each bar the
mean of two seeds, which are shown as black dots. Dashed lines at ±.01 are labelled "= within .01". Values from the official solutions
(seeds 42 / 43):

- "Avg − Best" (y from about −0.09 to 0.06). (i) $x$=100, $y$=50, "key 2": grey about −0.087 (−.086 / −.088), blue about −0.088 (−.091 /
  −.086). (ii) $x$=100, $y$=250, "key 4": grey about −0.040 (−.043 / −.037), blue about **+0.051** (+.044 / +.057), the only bar above zero.
  (iii) $x$=250, $y$=250, "key 3": grey about −0.075 (−.075 / −.076), blue about −0.052 (−.045 / −.059).
- "Avg − Ens" (y from about −0.01 to 0.16). (i): grey about −0.004, blue about −0.002, both within .01. (ii): grey about 0.054, blue about
  0.148 (.136 / .159). (iii): grey about 0.013, blue about 0.037 (.041 / .033).

i) 2: Training is short, same as LR=0.003

ii) 4: Best and avg flip – at high LR and longer training, not in the same basin

iii) 3: Long prefix – same as LR=0.003

## Slide 5 — Support in the literature

Pasted from a paper, top right: **Disentangling Linear Mode Connectivity**, Gül Sena Altıntaş, Gregor Bachmann, Lorenzo Noci, Thomas
Hofmann, ETH Zürich. Its abstract:

> Linear mode-connectivity (LMC) (or lack thereof) is one of the intriguing characteristics of neural network loss landscapes. While
> empirically well established, it unfortunately still lacks a proper theoretical understanding. Even worse, although empirical data
> points are abound, a systematic study of when networks exhibit LMC is largely missing in the literature. In this work we aim to close
> this gap. We explore how LMC is affected by three factors: (1) architecture (sparsity, weight-sharing), (2) training strategy
> (optimization setup) as well as (3) the underlying dataset. We place particular emphasis on minimal but non-trivial settings, removing
> as much unnecessary complexity as possible. We believe that our insights can guide future theoretical works on uncovering the inner
> workings of LMC.

Below, its Table 2, "Error barriers presented in percentage when changing the optimization setup for the minimal model, MLP with one
hidden layer and ReLU activation." The ADAM ↑ Lr column is highlighted in yellow:

| | SGD ↑ Lr | SGD ↑ Lr W-up | ADAM ↓ Lr | ADAM ↑ Lr | ADAM ↑ Lr + W-up |
| --- | --- | --- | --- | --- | --- |
| % $\mathcal{B}_ {\text{train}}$ | 0.00 | 0.00 | 0.00 | 2.92 | 0.17 |
| % $\mathcal{B}_ {\text{test}}$ | 0.05 | 0.02 | 0.06 | 2.86 | 0.23 |

Similar observations in the literature – Altintas et al

Higher LR leads to higher error barriers in mode connectivity

https://arxiv.org/abs/2312.09832

## Slide 6 — Question 1b

![Slide 6 — Question 1b](../images/09-optimization-loss-landscapes-quiz/slide-6.jpg)

Pasted from the quiz paper (Q1), in a slightly earlier wording than the final paper:

> **(b) How much shared training is enough? (8 points).**
>
> **This question changes.** The **full default recipe** (peak LR .003, linear decay to zero, 9,375 updates) is trained with
> `batch_order_seed` 1 from model seed 42. Second runs **fork from its checkpoint at update** $x$ (weights and optimizer state), for
> $x \in \lbrace 0, 100, 250, 1{,}000, 4{,}000 \rbrace$, continue from that point using `batch_order_seed` 2. All runs end at a
> validation loss of about 2.93.
>
> Let $D(x) = L(\text{Avg}) - \min(L_1, L_2)$ for the two final models. Which sketch of $D$ against the fork point $x$ (log axis) matches?
> The $D$ axis is log scale, linear within ±.01; the dotted line marks $D$ = .01.

Four sketches of "final D (symlog)" (ticks −.1 to 1) against "fork point x (log scale)" at 0, 100, 1k and 4k:

1. "a cliff": above 1 at $x$ = 0, then 0 from 100 on.
2. "falls steadily": about 1 at 0, falling gradually through 100 and 1k to about 0 at 4k.
3. "large until ~1,000, then drops": about 1 up to 1k, then 0 at 4k.
4. "below zero from 250 on": about 1 at 0, lower at 100, then slightly below zero from 250 on.

**How rapidly does the gain from weight averaging go away as we vary the fork point?**

## Slide 7 — Q1b

![Slide 7 — Q1b](../images/09-optimization-loss-landscapes-quiz/slide-7.jpg)

Top right, the definition of $D(x)$ from slide 6.

**Figure, left**, "Same init: D(t) along training": y "D = L(Avg) − min(L1, L2)" from 0 to about 2.8, x "update t" from 0 to 9,375. Two
series, seed 42 (dark orange) and seed 43 (light orange), for two full runs from the same initialization ($x$ = 0) compared at update
$t$. Both rise from 0, steeply at first: seed 42 about 1.0 at 1,000, 1.3 at 2,000, 1.8 at 4,000, 2.1 at 6,000, 2.4 at 8,000 and 2.56 at the
end; seed 43 a little higher throughout, about 1.45 at 2,000, 2.0 at 4,000 and 2.82 at the end.

**Figure, middle**, "Final D against the fork point": y "D = L(Avg) − min(L1, L2)" on a symlog axis ($10^{-2}$ to $10^0$ and below zero),
x "fork point x" at 0, 100, 250, 1000, 4000; dotted line at .01. Seed 42 (dark blue) and seed 43 (light blue) almost coincide, falling
steadily: about 2.6 and 2.8 at 0, .82 and .92 at 100, .36 at 250, .057 at 1,000, and −.004 at 4,000, just below zero (values from the
official solutions).

**Right**, the pasted question with its four sketches, as on slide 6.

**Option 2 is the right answer –**

- Not cliff: all fork points are small relative to the rest of the run (9k vs up to 4k)
- Not below zero: linear decay means that no big win from averaging
- Continuous, and not below zero → option 2

## Slide 8 — Q2a

![Slide 8 — Q2a](../images/09-optimization-loss-landscapes-quiz/slide-8.jpg)

Pasted from the quiz paper (Q2):

> **From the assignment (reference only).** Recall the schedule experiments of Problem 2. With the `wsd0.2` schedule at peak LR .003, the
> final validation loss is 2.935. In the dip-and-rewarm experiments of Problem 2(c), we lowered this run's LR for part of training and
> brought it back to .003 to see the impact of LR changes.
>
> **(a) A too-high start, before and after the cooldown (10 points).**
>
> **This question changes.** The `wsd0.2` run is launched with the **wrong peak LR**, .012 (4× too high). Partway through, the mistake is
> caught and the LR is **set to** .003 for the rest of training, with the same cooldown.

**Figure**, "launched at .012 (4x too high)": "peak LR (×10⁻³)" (ticks .75, 3, 12) against "update" (0, 3,750, 5,625, 7,500, 9,375). The
correct run (.003) is dotted at 3. The run "fixed at 3,750" (purple) is at 12 until update 3,750, then at 3, and decays to zero over the
cooldown, shaded from 7,500.

> The LR .012 run is fixed at update 3,750 (See Figure). Compare its validation loss with the baseline run (`wsd0.2` with LR .003) at
> update 5,000 (before the cooldown) and at the end of training. The fixed run is *ahead* if its loss is lower by more than .005, *level*
> if the two are within .005, and *behind* otherwise. Which sketch matches the fixed run at update 5,000 and at the end?

Five sketches of "fixed run minus correct run" (−.04 to .06) from update 5,000 to the end, with a grey band "level (±.005)" and the cooldown
shaded: 1. "behind, behind" (starts high and stays above the band); 2. "ahead, ahead or level" (drops below the band and comes back to it at
the end); 3. "ahead, behind" (below the band at 5,000, rising well above it by the end); 4. "level, behind" (in the band at 5,000, rising
in the cooldown); 5. "behind, level or ahead" (above the band at 5,000, falling below it by the end).

## Slide 9 — A3 information

![Slide 9 — A3 information](../images/09-optimization-loss-landscapes-quiz/slide-9.jpg)

**Remember your LR transient perturbation experiments**

**Figure**, "P2(c) dip-and-rewarm", five series in two panels against "update" (0 to 9,375): `lr0.003-wsd0.2-dip0.4-0.45-0.5x0.1`
(blue), `…dip0.4-0.45-0.5x0` (orange), `…dip0.4-0.45-0.5x0.5` (green), `lr0.003-wsd0.2-dip0.3-0.4-0.5x0.1` (red) and "control wsd0.2"
(dark brown).

- Left, "learning rate" (0 to 0.0030). The control warms up, holds 0.003 and decays linearly to zero from update 7,500. The blue, orange and
  green dips fall linearly from 0.003 at 40% of training (update 3,750) to a floor at 45% (0.0003, 0 and 0.0015) and return to 0.003 at
  50%. The red dip falls from 30% to a floor of 0.0003 at 40% and returns at 50%.
- Right, "val loss − control (wsd0.2)" (−0.08 to 0.04). All runs stay within about ±0.02 of the control until their dip. During each dip
  the loss falls far below the control: the blue, orange and red troughs go below the bottom of the axis (−0.08), the green one reaches
  about −0.075. After the LR returns, every run overshoots *above* the control and then decays back slowly: red, which spent longest
  low, peaks at about +0.031 near update 5,200 and is still about +0.008 at the end; blue and orange peak at about +0.017; green, the
  shallowest dip, at about +0.012 and ends about +0.003.

**Rough rule of thumb** – an LR change leaves a transient that goes away on the WD timescale, 1/(η\*wd) = 1/(.003\*.1) ≈ 3,333 updates

## Slide 10 — Q2 Answer

![Slide 10 — Q2 Answer](../images/09-optimization-loss-landscapes-quiz/slide-10.jpg)

Top right, the last paragraph of the question (slide 8).

**Correct option: 3** (ahead, then behind)

**Figure**, ".012 fixed at 3,750: ahead at 5,000, behind at the end": y "fixed run minus correct run" (−0.04 to 0.09), x "update" from 3,750
to 9,375, with the band "level (±.005)" and the cooldown shaded from 7,500. Seed 42 ("the diff's fork", dark purple) and seeds 43 and 44
(light purple) nearly coincide. Just after the fix the fixed run is about 0.03 behind; it falls into the band and below it by about update
4,100, reaches about −0.022 around 4,700 to 5,000 (a dot at 5,000), climbs slowly back to zero around 7,000, and keeps rising through the
cooldown to about +0.034 at the end (a dot). One light curve has a brief spike to about +0.005 near 6,100. (Official solutions: −.022 /
−.023 at 5,000 and +.034 / +.036 at the end, seeds 42 / 43; seed 44 −.024 and +.033.)

Right, a thumbnail of the pasted question with its schedule and the five sketches.

Worse at start – LR too high (*and norm too high*)

Drop in LR causes strong annealing effects, leading to wins. ~ 3k step transient

Once WD kicks in in the real run, we lose out since that's a better form of annealing

## Slide 11 — Rationale

One thing to look at – norm of weights

| RMS, layer-3 MLP matrix | At the fix (3,750) | Cooldown start (7,500) |
| --- | --- | --- |
| Correct run | .111 | .118 |
| .012, fixed | .228 (2x) | .144 (1.22x) |

Norm of weights in the high LR run is higher

Can reason about this from the unit 1 results, or from 'bounces' in the river valley

Leads to lower effective LR, so it's as if we're "cooling down early"

Pasted from a paper, bottom right: "i → ∞ gives us the equilibrium norm listed in table 1", with the equation (18) highlighted:

$$\widehat{\Vert \boldsymbol{\omega} \Vert} = \sqrt{\frac{\eta C}{2\lambda - \eta\lambda^2}} \approx \sqrt{\frac{\eta C}{2\lambda}} \qquad (\text{for } \lambda\eta \ll 2) \qquad (18)$$

From: **Konsson et al** arXiv 2305.17212

## Slide 12 — Q2b

![Slide 12 — Q2b](../images/09-optimization-loss-landscapes-quiz/slide-12.jpg)

Pasted from the quiz paper (Q2):

> **(b) A too-low start, fixed early or late (10 points).**
>
> **This question changes.** The `wsd0.2` run is launched at .00075 (4× too low) and fixed the same way, at one of three points, or left
> alone.

**Figure**, "launched at .00075 (4x too low)": "peak LR (×10⁻³)" (.75, 3, 12) against "update" (0, 1,875, 3,750, 5,625, 7,500, 9,375). The
correct run (.003) is dotted at 3. The runs start at .75 and rise to 3 at their fix: "fixed at 1,875" (purple), "fixed at 3,750" (blue),
"fixed at 5,625" (orange); all decay to zero over the cooldown, shaded from 7,500.

> Consider the four 0.00075 LR runs: three are fixed at updates 1,875, 3,750 or 5,625 (20%, 40%, 60% of training, see figure) and one is
> left alone. Rank the choices of when (and whether) to fix the LR based on validation loss. Each option has the lowest loss choice first.
>
> 1. 20% < 40% < 60% < left alone · 2. 20% < 40% < left alone < 60% · 3. 20% < left alone < 40% < 60% ·
> 4. 20% = 40% = 60% (within .005) < left alone

**What happens if we increase LR mid run?**

## Slide 13 — Answer / rationale:

![Slide 13 — Answer / rationale:](../images/09-optimization-loss-landscapes-quiz/slide-13.jpg)

Top right, the last paragraph and options of slide 12.

**Figure**, "Launched at .00075: fixing late is worse than never fixing": bars of "final validation loss" (y from 2.93 to 2.98), labelled
values for seed 42 and black dots for seeds 43 and 44: "fixed at 20%" 2.939 (blue), "fixed at 40%" 2.953 (blue), "left alone" 2.964 (grey),
"fixed at 60%" 2.976 (orange). The seed dots sit close to their bars.

**Correct answer – 20 < 40 <** none **< 60**

Interaction to observe – we need both high LR (to make progress) and low (to anneal)

Rule of thumb – adapting to the new LR takes 1/(wd\*eta) ~ 3k steps.

## Slide 14 — Q3

Pasted from the quiz paper (Q3):

> **From the assignment (reference only).** Recall the evaluation-only EMA of the weights in Problem 2(b) (decay .999, a window of about
> 1,000 updates). It helps a lot at constant LR and slightly hurts at the end of schedules that decay to zero. At a constant LR of .003
> after the warmup, the final validation loss is 3.099 for the raw weights and 2.973 for the EMA.
>
> **(a) The best peak LR for constant LR plus EMA (10 points).**
>
> **This question changes.** The constant-LR run at peak LR **.0015 and .006**, with the same EMA.
>
> Let $L_{.0015}$, $L_{.003}$ and $L_{.006}$ be the final validation losses of the EMA weights at the three peak LRs. Which ranking do you
> predict?
>
> 1. $L_{.0015} \lt L_{.003} \lt L_{.006}$ · 2. $L_{.003}$ is the lowest of the three · 3. $L_{.006} \lt L_{.003} \lt L_{.0015}$ ·
> 4. All three within .005

## Slide 15 — A3 data

![Slide 15 — A3 data](../images/09-optimization-loss-landscapes-quiz/slide-15.jpg)

**Figure**, "P2(b) EMA of parameters": two panels against "update" (0 to 9,375). Four schedules at peak LR .003, by colour:
`lr0.003-wsd0.0` (blue, constant LR after warmup), `lr0.003` (orange, the default linear decay), `lr0.003-cos` (green, cosine) and
`lr0.003-wsd0.2` (red). Solid lines are the raw weights; dotted, dashed and dash-dotted lines are EMAs with decay 0.99, 0.999 and 0.9995.

- Left, "val loss" (2.9 to 3.4). The raw constant run (blue) flattens and ends near 3.10; raw `wsd0.2` (red) follows it until its decay at
  7,500, then drops to about 2.935; raw linear (orange) and cosine (green) end near 2.93. The EMA curves start above their raw curves (the
  longer the window, the later they come down) and then run below them; the constant run's EMAs end near 3.0 or a little below.
- Right, "regret vs raw lr0.003" (−0.15 to 0.25), each curve minus the raw linear run. Raw constant (blue solid) rises steadily to about
  +0.17 at the end; raw `wsd0.2` (red solid) follows it up to about +0.125 near update 7,500 and then falls to about +0.01; raw cosine
  (green solid) is a little above zero early, a little below (down to about −0.03) from about 4,000 to 8,000, and ends just above zero.
  The 0.99 EMAs (dotted) dip to about −0.10 between about 1,000 and 2,000 and climb back. At the end, the constant run's EMAs are about
  +0.05 to +0.07, far below its raw +0.17, while every decaying schedule's EMAs end slightly above zero, above their raw curves.

**Remember your EMA runs -** at constant LR the EMA closes ~73% of the gap to linear decay; under a decay to zero it only (slightly) hurts
at the very end

## Slide 16 — Q3 answer

![Slide 16 — Q3 answer](../images/09-optimization-loss-landscapes-quiz/slide-16.jpg)

Top right, the last paragraph and options of slide 14.

**Figure**, "Constant LR + EMA: the lowest peak LR wins": "final validation loss" (2.95 to about 3.19) against "peak .0015", ".003",
".006". Four series: "EMA .999, seed 42" (dark blue, labelled 2.961, 2.973, 3.029); "raw weights, seed 42" (grey dashed, about 3.058,
3.100, 3.185); "EMA .999, seed 43" and "EMA .999, seed 44" (lighter blue, nearly on top of seed 42, the highest about 2.979 at .003 and
3.033 at .006). Every series rises with the peak LR.

**The answer: option 1**

We have *constant* lr, so LR is too high. EMA should help

Does EMA bring the optimal LR down enough? No, losses are way high!

## Slide 17 — Some refs to the literature

![Slide 17 — Some refs to the literature](../images/09-optimization-loss-landscapes-quiz/slide-17.jpg)

Pasted from a paper, top right: **Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations**, Alexander Hägele, Elie
Bakouch, Atli Kosson, Loubna Ben Allal, Leandro Von Werra, Martin Jaggi (EPFL, Hugging Face).

**Figure** (the paper's Figure 10), two panels of "Perplexity" (up to 30) against "Steps" (0 to about 65,000), both for a 210M model:

- "SWA of Long Constant LR (210M)": the constant-LR run (dark blue) falls to about 19 at the end; its stochastic weight average ("SWA
  Constant LR", yellow) is lower throughout, ending about 17. Lighter blue branches cool down from the constant run at about 20k, 30k, 40k,
  50k and 60k steps, and each ends a little below the yellow curve at the same step.
- "SWA of Long Cosine LR (210M)": cosine runs of several lengths (red, lighter for shorter), and the SWA of the longest one (green), which
  runs along the lower envelope of the shorter cosine runs.

Caption: "Figure 10: **SWA improves generalization and simulates decayed learning rates.** Using SWA for the constant LR phase (left)
strongly boosts the loss, but a gap to the cooldown remains. SWA also improves the generalization of a cosine schedule (right), where the
intermediate checkpoints of SWA largely overlap with optimal loss trajectory of shorter cosine runs."

## Slide 18 — Part b

![Slide 18 — Part b](../images/09-optimization-loss-landscapes-quiz/slide-18.jpg)

Pasted from the quiz paper (Q3):

> **(b) When the EMA stops helping (10 points).**
>
> **This question changes.** The `wsd0.5` schedule at peak LR .003 (constant, then a linear decay to zero over the last 50% of training,
> from update 4,688), with the same EMA.
>
> In the `wsd0.5` run, let $\Delta(t)$ be the EMA's validation loss minus the raw weights' at update $t$. When does $\Delta$ become
> positive (EMA worse) for good?

Four sketches of "EMA minus raw val loss" (−.1 to .03) from update 4,688 to 9,375, each with a dotted line for the LR ("not to scale")
falling to zero, the region above zero labelled "EMA worse" and below "EMA better". Each curve starts at about −.1:

1. "at the start of the cooldown": jumps above zero right at 4,688 and stays there.
2. "around the middle of the cooldown": rises smoothly, crossing zero near the middle.
3. "late in the cooldown (LR below .15x peak)": rises, crossing zero just before the end.
4. "never: the EMA stays better": rises towards zero but ends below it.

## Slide 19 — Part b answer

![Slide 19 — Part b answer](../images/09-optimization-loss-landscapes-quiz/slide-19.jpg)

Top right, the last paragraph of slide 18.

**Figure, left**, "wsd0.5: the EMA turns worse only very late (LR .075× peak)": y "EMA minus raw validation loss" (about −0.09 to 0.025),
x "update" (about 2,500 to 9,375), the cooldown shaded and labelled "cooldown from 4,688". Seed 42 (dark purple) and seed 43 (light). At
about update 2,500 the EMA is still behind (about +0.026 and +0.01); it moves ahead by about 2,900 and its lead grows to about −0.09 near
the start of the cooldown. Through the cooldown the difference rises almost linearly, passes a dashed line at about update 8,672 (labelled
at the bottom "LR = .15× peak") while still slightly negative, crosses zero at a dotted line labelled "9,024", and ends about +0.007.

**Right**, a cropped copy of the right panel of slide 15 ("…of parameters", "regret vs raw lr0.003").

EMA is helpful mid training run, then regret gets worse only at the end of training

Matches the general A2 results very closely

Decay is generally more effective than EMA

*"A2" as printed; the EMA runs are those of Assignment 3, Problem 2(b) (quiz paper, Q3).*

## Slide 20 — Q4

![Slide 20 — Q4](../images/09-optimization-loss-landscapes-quiz/slide-20.jpg)

Pasted from the quiz paper (Q4):

> **From the assignment (reference only).** Recall the dip-and-rewarm experiments of Problem 2(c). A dip multiplies the LR of the
> `wsd0.2` control (peak .003) by a factor that falls linearly from 1 to a floor and then returns linearly to 1. The starter dip runs from
> 40% to 50% of training with a floor of 0.1× at 45%, and gives a large temporary gain at its bottom.
>
> **(a) Same area, different shape (10 points).**
>
> **This question changes.** A **shallow, long dip** from 35% to 55% of training with a floor of 0.55× at 45%. It removes the same LR area
> as the starter dip (422 updates' worth of peak LR).

**Figure**, "(a) two dips, same LR area": "LR / .003" (0 to 1) against training fraction (35%, 45%, 55%, 80%, 100%). The control (dotted)
holds 1 and decays from 80% to zero at 100%. The "starter dip (deep, short)" (solid purple) is a narrow V from 40% to 50%, down to the
"floor .1" at 45%; the "(a) shallow, long" dip (dashed blue) is a wide, shallow V from 35% to 55%, down to the "floor .55".

> Which sketch matches the two dips' regret curves? ("About the same overshoot": within a factor of 1.5.)

Four sketches of "regret (0 = control)" (−.1 to .03) from 35% to 75%, with the deep dip solid purple and the shallow one dashed blue, the
"trough" and "overshoot" labelled: 1. "smaller trough, clearly smaller overshoot"; 2. "smaller trough, about the same overshoot"; 3. "same
trough, same overshoot"; 4. "smaller trough, clearly larger, longer overshoot".

## Slide 21 — Q4 answer

![Slide 21 — Q4 answer](../images/09-optimization-loss-landscapes-quiz/slide-21.jpg)

Top right: "Which sketch matches the two dips' regret curves? ("About the same overshoot": within a factor of 1.5.)"

**Figure**, "Same LR area: smaller trough, the same overshoot": y "regret against the wsd0.2 control" (−0.12 to 0.02), x "update" (about
2,800 to 9,000), with an "overshoot window" shaded from about 5,300 to 7,400. Two series:

- "part (c) dip: 40–50%, floor .1×" (blue): near zero until about 3,750, then plunges to a trough of about −0.117 near 4,200, is back at
  zero by about 4,700, overshoots to about +0.010 to +0.015 from about 4,900, and decays to about +0.005 by the end.
- "shallow, long: 35–55%, floor .55×" (orange): starts falling earlier, about 3,300, to a shallower trough of about −0.070 near 4,200,
  returns to zero later, about 5,100, and then overshoots by about the same amount as the blue curve, the two overlapping from about 5,300
  on.

Official solutions (seeds 42 / 43): troughs −.117 / −.119 (deep) and −.070 / −.071 (shallow); mean overshoot over updates 5,300–7,400
+.0103 / +.0092 and +.0115 / +.0120; ratio 1.1 / 1.3.

**Option 2:** smaller trough, similar overshoot

Observe – deep + shallow have the same area. In A2, we saw the area way key to overshoot

Valley itself is controlled by the transient, not the area.

*"A2" and "way" as printed; the dip experiments are Assignment 3, Problem 2(c).*

## Slide 22 — Some interesting stuff from the literature

![Slide 22 — Some interesting stuff from the literature](../images/09-optimization-loss-landscapes-quiz/slide-22.jpg)

Pasted from a paper, top right: **Scaling Law with Learning Rate Annealing**, Howe Tissue, Venus Wang, Lu Wang.

> Overall, we discover that the validation loss of a language model at any step is determined by two factors: the forward area $S_1$ under
> the LR curve and the degree of LR annealing $S_2$ at that step. Formally, the expectation of loss $L$ at step $s$ of a language model
> follows::

$$L(s) = L_0 + A \cdot S_1^{-\alpha} - C \cdot S_2, \qquad S_1 = \sum_{i=1}^{s} \eta_i, \qquad S_2 = \sum_{i=1}^{s} \sum_{k=1}^{i} (\eta_{k-1} - \eta_k) \cdot \lambda^{i-k} \qquad (1)$$

The first line and $S_1$ are highlighted in yellow.

> where $\eta_i$ is the learning rate at step $i$, and $\lambda$ is a hyper-parameter representing the decay factor for LR annealing
> momentum (see Sec. 3 in detail), which typically ranges from 0.99 to 0.999. $L_0$, $A$, $C$, $\alpha$ are undetermined positive
> constants. $S_1$ is also known as the summed learning rate (Kaplan et al., 2020), and $S_2$ represents the LR annealing area. A
> visualization of $S_1$ and $S_2$ is provided as Fig. 1.

**Figure** (a strip of three panels from the paper; above it the caption of a panel not shown, "(d) Full Loss curve prediction of the WSD
LRS (20% cosine annealing to $\eta_{min}$ = 0) (Hu et al., 2024)"): a cyclic "Learning Rate Curve" (×10⁻⁴) that repeatedly falls from 2.0
to 0 and jumps back, over 0 to 60,000 steps; the validation loss over the same steps, "Ground Truth Loss" dots on a dashed "Prediction
Curve"; and a zoom on 30,000 to 55,000 steps where the loss oscillates between about 2.72 and 2.81 with each cycle and the prediction
follows it, "Mean Prediction Error = 0.322%". Caption below: "(e) Full Loss curve prediction of the Cyclic LRS (Smith, 2017) including
multiple unseen LR re-warmup stages."

Tissue et al, https://arxiv.org/abs/2408.11029

## Slide 23 — Part b

![Slide 23 — Part b](../images/09-optimization-loss-landscapes-quiz/slide-23.jpg)

Pasted from the quiz paper (Q4):

> **(b) Instant or gradual rewarm (10 points).**
>
> **This question changes.** Two runs on the control: run A cools **linearly to zero** between 30% and 40% of training and then **jumps
> back** to .003; run B cools the same way and then **re-warms linearly** from 0 to .003 between 40% and 60%.

**Figure**, "(b) cooldown to 0, then two rewarms": "LR / .003" (0 to 1) against training fraction (30%, 40%, 60%, 80%, 100%). Control
dotted; "run A: instant rewarm" (solid purple) falls from 1 at 30% to 0 at 40% and jumps straight back to 1; "run B: 20% ramp" (dashed
blue) falls the same way and climbs linearly back to 1 at 60%. Both decay to zero from 80%.

> Let $L_A$ and $L_B$ be the final validation losses of runs A and B. Which interval contains $L_A - L_B$?
>
> 1. (−∞, −.005) · 2. [−.005, .005) · 3. [.005, ∞)

## Slide 24 — Part b answer

![Slide 24 — Part b answer](../images/09-optimization-loss-landscapes-quiz/slide-24.jpg)

Top right, the last paragraph and options of slide 23.

**Figure**, "The gradual rewarm costs more: L_A − L_B = −.010": y "regret against the wsd0.2 control" (0 to about 0.045), x "update"
(about 5,250 to 9,375), the cooldown shaded from 7,500. Two series:

- "A: cool 30–40%, jump back (end +0.004)" (blue): about +0.012 at the start of the chart, a peak of about +0.016, then down unevenly to
  about +0.006 at 7,500 and +0.004 at the end.
- "B: cool 30–40%, ramp back 40–60% (end +0.015)" (orange): about zero at the start of the chart, rising steeply to about +0.042 near
  updates 5,700 to 6,000, then down to about +0.025 at 7,500 and +0.015 at the end.

**Gradual rewarm is worse here**

Why? Loss of useful high-LR steps.

We're undertrained so we want to spend time at high LRs

## Slide 25 — Q5

Pasted from the quiz paper (Q5):

> **From the assignment (reference only).** Recall the full-batch experiments of Problem 3(a): gradient descent on the first $N$ training
> sequences for 1,500 updates, with $\lambda_{\max}$ measured on the training set every 25 updates. In the clean case ($N$ = 32,
> $\eta$ = .01, d8), $\eta\lambda_{\max}$ first exceeds 2 at update 375.
>
> **(a) How far above 2 at a large step size (10 points).**
>
> **This question changes.** $N$ = **256** sequences and $\eta$ = **0.2**.
>
> From update 100 on, while the training loss is still above 1 (before the sequences are memorized), which interval contains the median of
> $\eta\lambda_{\max}$?
>
> 1. (0, 2.2) · 2. [2.2, 3) · 3. [3, 6) · 4. [6, ∞) · 5. The run diverges

## Slide 26 — Evidence from assignment

![Slide 26 — Evidence from assignment](../images/09-optimization-loss-landscapes-quiz/slide-26.jpg)

**Figure**, "P3(a) full-batch GD, embedding x16: a_i_ii": three panels, six runs: N=32 at lr=0.01 (blue), 0.02 (orange), 0.03 (green), and
N=16 at lr=0.01 (red), 0.02 (purple), 0.03 (brown).

- Left, "lambda_max (dashed: 2/eta)" on a logarithmic axis against "update" (0 to 1,500), with dashed lines at 2/η = 200, 100 and about
  67. Every run's sharpness rises from about 30 to above its own line and stays above it for a while. Blue (N=32, .01) rises slowly,
  crosses 200 near update 380 and stays around 250 to 270 to the end. Red (N=16, .01) rises fast to about 270 by update 250 and holds there
  until about 650, then falls steadily to about 115 at the end, well below its line. Orange (N=32, .02) peaks around 140 to 150 at updates
  200 to 300, above its line at 100, and declines to about 75. Purple (N=16, .02) peaks near 175 at about 200, then falls through 100 near
  update 500 and keeps falling. Green (N=32, .03) peaks about 140 near 200 and falls below 67 by about 750; brown (N=16, .03) peaks about
  130 near 130 and falls below 67 by about 450, far below it by the end.
- Middle, "lambda_max" against "training loss (decreasing →)" (logarithmic, about 10 down to 0.03). All runs sharpen steeply while the
  loss is still near its starting value of about 8, then sharpness falls as the loss falls. Red and blue sit highest; blue stops at a loss
  of about 1.3.
- Right, "training loss" (logarithmic) against "update": blue falls slowest, to about 1.3 at 1,500; red and orange reach about 0.14;
  green about 0.055, purple about 0.045 and brown about 0.025.

**Eos-like, but not quite EoS plots**

Differences?

- LR seems to affect the target point and plateau
  - Generally overshoots relative to the EoS predictions
- Sample size (and LR) affect entry to the edge and the 'time on plateau'
- Not perfectly EoS – eventually falls off the edge.

## Slide 27 — Related stuff

![Slide 27 — Related stuff](../images/09-optimization-loss-landscapes-quiz/slide-27.jpg)

Pasted from a paper, top right: **Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability**, Jeremy Cohen, Simran
Kaur, Yuanzhi Li, J. Zico Kolter, Ameet Talwalkar (Carnegie Mellon University, Bosch AI, Determined AI).

Cross entropy losses show deviation from the 'precise edge'

**Figure** (the paper's Figure 31, "**Gradient descent.** Refer to the Figure 29 caption for more information."): six panels, four step
sizes, $\eta$ = 2/20 (blue), 2/50 (orange), 2/80 (green), 2/110 (red); dotted vertical lines mark when each run's sharpness reaches its
threshold, and dashed horizontal lines in the sharpness panels mark the thresholds 20, 50, 80 and 110.

- "train loss (iteration)": from about 2.3, falling fastest at the largest step (blue reaches about 0 by about 800 iterations, with
  spikes) and slowest at the smallest (red, about 0.15 at 2,750).
- "sharpness (iteration)": each run's sharpness climbs to its threshold and then stays near or somewhat above it rather than exactly on
  it: green around 80 to 95, red climbing past 110 to about 125, orange around 50 to 60 and later lower, blue around 20 to 25.
- "train accuracy (iteration)": all reach 1.0, blue first.
- "distance from gradient flow" (against "time", 0 to 50): each run stays on the gradient-flow path until its threshold, then departs,
  blue furthest (past 50).
- "sharpness (time)": gradient flow (black) rises to about 145 and turns down; each run follows it up to its own threshold and then
  levels off around it.
- "test accuracy (iteration)": all about 0.4.

## Slide 28 — Answer/rationale

![Slide 28 — Answer/rationale](../images/09-optimization-loss-landscapes-quiz/slide-28.jpg)

Top right, the last paragraph and options of slide 25.

**Overshoots, as we expect**

**Also, larger sample size means we 'don't fall off the edge'**

**Figure**, "N = 256, η = 0.2: the edge sits near 4.6, not 2": "η·λ_max" (2 to about 10) against "update (dotted: training loss falls below
1)" (0 to 1,500). A shaded band from 3 to 6 is labelled "option 3: [3, 6)"; a dashed line marks 2; dotted vertical lines at about 840
(light, seed 43) and 965 (dark, seed 42) mark where each run's training loss falls below 1. Seed 42 (dark blue) starts about 3.7, spikes
to about 9.5 at update 50 and about 7.8 at 100 to 125, settles between about 4 and 4.8 from 200 to 600, spikes to about 6 near 650, 7.6
near 750 and 7.2 near 825, stays about 4.5 to 5.6 until about 1,100, and then falls to about 3.5 near 1,250 and about 2.8 at 1,475. Seed
43 (light blue) is similar, with a first spike to about 10.2 at update 25 and later peaks of about 8 near 675 and 825 and 7.4 near 1,000;
it ends about 2.6. Neither run diverges. (Official solutions: median 4.66 / 4.63 for seeds 42 / 43.)

## Slide 29 — Part b

Pasted from the quiz paper (Q5):

> **(b) Depth and progressive sharpening (10 points).**
>
> **This question changes.** The clean case at **depth 4 and depth 16** (width 512, 64-dimensional heads), next to the standard depth 8.
>
> Let $t_L$ be the first update at which $\eta\lambda_{\max} \gt 2$ at depth $L$. Which ranking do you predict?
>
> 1. $t_4 \lt t_8 \lt t_{16}$ · 2. All three within 20% of each other · 3. $t_{16} \lt t_8 \lt t_4$ · 4. $t_8$ is the earliest of the three

## Slide 30 — Part b answer

![Slide 30 — Part b answer](../images/09-optimization-loss-landscapes-quiz/slide-30.jpg)

Top right, the last paragraph and options of slide 29.

**Figure**, "Deeper networks reach the edge sooner: t16 < t8 < t4": "η·λ_max" (0 to about 3.2) against "update" (0 to 1,500), with a dashed
line at 2 and a dot where each curve first crosses it. Three series, all starting at about 0.2 to 0.3:

- "depth 16 (crosses 2 at 225)" (orange): the fastest climb; peaks at about 3.2 near update 500, holds about 2.85 to 2.95 until about 900,
  then declines to about 2.15 at the end.
- "depth 8 (crosses 2 at 375)" (blue): levels at about 2.6 to 2.8 from about 500 to 900, then declines to about 2.3.
- "depth 4 (crosses 2 at 575)" (grey): the slowest; levels at about 2.4 to 2.55 from about 900 on.

Deeper networks reach the edge sooner.

Also partly associated with the fact that they generally train faster too.

## Slide 31 — Observation from the EoS paper

Pasted from a paper (the Edge of Stability paper of slide 27, appendix D), with part of the last sentence highlighted in yellow:

> **D Empirical study of progressive sharpening**
>
> In this appendix, we empirically study how problem parameters such as network width, network depth, and dataset size affect the degree
> to which progressive sharpening occurs. To study progressive sharpening on its own, without the confounding factor of instability, we
> train neural networks using gradient flow (Runge-Kutta) rather than gradient descent. Informally speaking, gradient flow does "what
> gradient descent would do if gradient descent didn't have to worry about instability."
>
> We observe that progressive sharpening occurs to a greater degree: (1) for narrower networks than for wider networks (which is
> consistent with infinite-width NTK theory), **(2) for deeper networks than for shallower networks** [highlighted], and (3) for larger
> datasets than for smaller datasets.

## Slide 32 — Q6

Pasted from the quiz paper (Q6):

> **From the assignment (reference only).** Recall Problem 4(b): weight decay moves $\lambda_{\max}$ at nearly fixed loss through
> rescaling symmetries. The default mask decays the hidden and readout matrices (including the LM head) but not the embedding or the
> RMSNorm gains. With this mask and peak LR .003, weight decay 0, .1 and .3 give a final $\lambda_{\max}$ of about 2.5, 6 and 15.
>
> **(a) Decaying every tensor (10 points).**
>
> **This question changes.** Weight decay .1 is applied to **every tensor**, including the embedding and all RMSNorm gains.
>
> Which interval contains the run's final $\lambda_{\max}$ divided by the default run's (same seed)?
>
> 1. (0, .8) · 2. [.8, 1.2) · 3. [1.2, ∞)

## Slide 33 — Q6 Assignment data

From the assignment: messing with sharpness by messing with weight decay

| Training change | Final λ_max | Top eigenvector |
| --- | --- | --- |
| weight decay 0 | 2.55 | RMSNorm gains 70%, head 24% |
| weight decay .1 (default) | 5.95 | LM head |
| weight decay .3 | 14.9 | LM head 94% |

Higher weight decay → higher lambda max

Weight decay shrinks weights, compensated by RMS norm gains.

## Slide 34 — Q6 answer and rationale

![Slide 34 — Q6 answer and rationale](../images/09-optimization-loss-landscapes-quiz/slide-34.png)

Top right, the last line and options of slide 32.

**Figure**, "Decaying the gains too flattens the head: ratio .67–.72": "final λ_max (64-sequence probe)" (0 to 7) for seeds 42, 43 and 44,
two bars each, "default mask" (grey) and "every tensor decayed" (blue): about 6.2 and 4.3 ("ratio 0.69"), 4.9 and 3.3 ("ratio 0.67"), 4.55
and 3.3 ("ratio 0.72"). In each pair the run with every tensor decayed is lower.

**Key** – if we decay the RMSnorm gains, renormalization is no longer trival!

Sharpness goes back down, since we can no longer scale down the matrices

*Observation, not printed: these are the paired runs of the official solutions ("a default run of its own at each seed"), whose ratios
are .69 / .67 / .72; the solutions' main table lists a different default run at seed 42, 5.97, with the ratio .72.*

## Slide 35 — Part b

Pasted from the quiz paper (Q6):

> **(b) Trading LR for weight decay (10 points).**
>
> **This question changes.** The default mask, with the peak LR $\eta$ and the weight decay $w$ changed **together at a fixed product**
> $\eta w = 3 \times 10^{-4}$, the default value:
>
> | Run | Peak LR $\eta$ | Weight decay $w$ | $\eta w$ |
> | --- | --- | --- | --- |
> | S | .001 | .3 | $3 \times 10^{-4}$ |
> | Default | .003 | .1 | $3 \times 10^{-4}$ |
> | T | .01 | .03 | $3 \times 10^{-4}$ |
>
> Let $\lambda_S$, $\lambda_{\text{def}}$ and $\lambda_T$ be the final $\lambda_{\max}$ of runs S, Default and T. Which ranking do you
> predict?
>
> 1. All three within 20% of each other · 2. $\lambda_S \gt \lambda_{\text{def}} \gt \lambda_T$ · 3. $\lambda_T \gt \lambda_{\text{def}} \gt \lambda_S$ ·
> 4. $\lambda_{\text{def}}$ is the highest of the three

## Slide 36 — Part b answer

![Slide 36 — Part b answer](../images/09-optimization-loss-landscapes-quiz/slide-36.jpg)

Top right, the last paragraph and options of slide 35.

**Figure**, "The same ηw = 3×10⁻⁴, very different sharpness": bars of "final λ_max (64-sequence probe)" (0 to 12), labelled: "S: η .001,
w .3" 11.5 (orange), "default: η .003, w .1" 6.0 (grey), "T: η .01, w .03" 3.0 (blue).

Not a trick question – LR\*wd is a useful optimization variable

But, it doesn't control sharpness. Higher WD → higher sharpness.

## Slide 37 — Q7

Pasted from the quiz paper (Q7):

> **From the assignment (reference only).** Recall Problem 4(c). From the SGDM checkpoint at 100M tokens, removing the component of each
> update in the top-10 Hessian eigenspace costs nothing over 300 steps, while keeping only that component makes no progress.
>
> **Adam fed only the top subspace (10 points).**
>
> **This question changes.** The keep-only experiment on the **AdamW checkpoint** at 100M tokens: the minibatch gradient is replaced by
> its component in the top-10 eigenspace of the Hessian **before AdamW sees it**, for 300 steps, with the eigenvectors recomputed every 25
> steps. AdamW's moment estimates are carried over from the checkpoint, not reset.
>
> Which interval contains the validation loss after the 300 steps minus the validation loss at the checkpoint (positive if the loss went
> up)?
>
> 1. (−∞, −.05) · 2. [−.05, .05) · 3. [.05, .3) · 4. [.3, ∞)

## Slide 38 — Assignment data

![Slide 38 — Assignment data](../images/09-optimization-loss-landscapes-quiz/slide-38.jpg)

**Figure**, "P4(c) SGDM continuation: full / top-k only / top-k removed": four panels against "step" (about 1,525 to 1,825). Nine runs
continue from one SGDM checkpoint: `c-full` (blue), `c-full-lr0.3` (orange), `c-removed` (green), `c-removed-k2` (red), `c-removed-k20`
(purple), `c-removed-lr0.3` (brown), `c-removed-refresh5` (pink), `c-top` (grey) and `c-top-lr0.3` (olive). Most stop at about step
1,675; `c-full`, `c-removed` and `c-top` continue to about 1,825.

- "train loss (20-step avg)" (3.63 to 3.85): `c-top` rises, from about 3.75 to about 3.84; `c-top-lr0.3` stays about flat near 3.75 to
  3.76; the full and removed runs fall together from about 3.735 to about 3.71 at 1,675, and `c-removed` to about 3.63 at 1,825;
  `c-removed-lr0.3` falls from about 3.725 to about 3.675.
- "val loss (64 rows)" (3.625 to 3.825): all start at about 3.715. `c-top` rises to about 3.82 at 1,825; `c-top-lr0.3` stays flat at about
  3.715. The full and removed runs (including k2, k20 and refresh5) fall together to about 3.665 at 1,675, and `c-full` and `c-removed`
  continue together to about 3.625 at 1,825. `c-removed-lr0.3` and `c-full-lr0.3` (overlapping) fall fastest, to about 3.628 at 1,675.
- "fraction of minibatch grad in top-k subspace" (0 to 0.14): `c-full` (blue) and `c-top` (grey) mostly between about 0.05 and 0.14;
  `c-removed` (green) mostly 0.01 to 0.05; the other removed runs about 0.005 to 0.045, with a pink spike to about 0.12 early on.
- "lambda_max (dotted: 2(1+beta)/eta)" (logarithmic): two dotted threshold lines, one near 15 (olive) and one near 4.5. The measured
  sharpness of every run sits about 2.5 to 3.2, `c-removed-refresh5` (pink) up to about 3.9, and `c-top` (grey) climbing to about 4 by
  step 1,800.

**From the assignment:** top 10 directions are very small, so using just them does nothing.

*Observation, not printed: in this chart the top-only run at the base learning rate (`c-top`) does not stay level; its training and
validation losses rise by about 0.1 over 300 steps. At the reduced rate (`c-top-lr0.3`) it stays level.*

## Slide 39 — Answer and rationale

![Slide 39 — Answer and rationale](../images/09-optimization-loss-landscapes-quiz/slide-39.jpg)

Top right, the last paragraph and options of slide 37.

**Figure**, "Adam fed only the top subspace blows up (+3.5)": "validation loss" (about 3.2 to 7.8) against "steps after the AdamW checkpoint
(100M tokens)" (0 to 300, points every 25). Two series:

- "only the top-10 component, then AdamW (3.32 → 6.86)" (orange): about 4.05 at steps 25 and 50, 6.9 at 75, 6.5 at 100, a peak of about
  7.7 at 125, then between about 5.7 and 6.3 until 275, and 6.86 at 300.
- "the full gradient (3.32 → 3.28)" (grey): nearly flat, easing from 3.32 to 3.28.

**Correct option (4):** blowup.

**Why?** Reason about Adam's second moment behavior. Small gradient norm + normalization = blowup
