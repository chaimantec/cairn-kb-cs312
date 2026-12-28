---
title: "Quiz 6 review — Dropout, Learning Rate Schedules & EMA Predictions (answer slides)"
lecture: "Quiz 6 (Generalization) review"
catalog_position: 17
slides: 56
source_pdf: https://deep-learning-alchemy.github.io/assets/quizzes/generalization_answer_slides.pdf
quiz_paper: https://deep-learning-alchemy.github.io/assets/quizzes/generalization_prediction_quiz.pdf (its text, and the site's interactive answer key, are in ../quizzes/17-generalization-quiz.md)
numbering: "the deck prints no slide numbers (its text layer has none, and none is visible on the pages); slide N = PDF page N (1-56). The small 8 and 14 inside the embedded figures of slides 36 and 37 are page numbers of the assignment report they come from, and are cropped off the pages"
provenance: "Transcribed by Claude Opus 5.6 on 2026-12-28 from the embedded figures at native resolution and page renders. Values not printed on a chart were measured from the pixel positions of the markers against the axis ticks, or read by eye where markers overlap, and are approximate. Checked against printed values: slide 25's and 28's points against the answer key's losses for Q4(b) and Q6(b) (seven points, all within 0.0001), slide 10's and 17's curves against their printed fits and gains, and every printed value against the answer key where it gives one. No separate audit pass was run."
images: "24 slides are rendered and shown under their headings (4, 7, 10, 11, 13, 14, 16, 17, 19, 20, 22, 25, 28, 31-33, 35-37, 40, 43, 45, 46 and 55). Not rendered: the title (1); the text-only slides 2, 8, 23, 38, 41 and 44; slides that paste question text or a table from the paper (6, 9, 12, 15, 18, 21, 24, 27, 34, 39, 42, 48), transcribed in the quiz file; slide 29, whose table is transcribed; slide 3, which is slide 4 without the answer's box; slide 5, the left half of Lecture 11's slide 60; slides 26, 30 and 47, which repeat the charts of 25, 28 and 46; slides 49-54, the build of slide 55; and slide 56 (announcements)."
---

# Quiz 6 review — Dropout, Learning Rate Schedules & EMA Predictions: slide-by-slide

Text and figures of the answer slides for the Stanford CS312 "Deep Learning Alchemy" (Fall 2026) quiz on the generalization unit. The deck's
title slide calls it "Quiz 6 - Generalization" (11/19), the quiz paper "Outcome Prediction Quiz: Generalization" and the course site "Quiz:
Generalization". The slides call the seven questions "Problem 1" to "Problem 7". Cite these as "slide N", which is PDF page N. Charts are
described in prose, since the KB is read as text. Printed typos are kept as printed. Values read from charts are approximate; values quoted
as printed are exact.

Unless a chart says otherwise, the model is d8 on 30,000 DNA sequences of length 1,024, trained for 32 epochs at peak learning rate 0.003, weight
decay 3.2 and batch 64 with linear decay. NLL is the negative log-likelihood (the loss), and SD in a caption on error bars is the standard
deviation (in Problem 2 it also abbreviates stochastic depth).

Companion pages: [wiki page for this review](../../wiki/17-dropout-learning-rate-schedules-ema-quiz.md) ·
[transcript](../transcripts/17-dropout-learning-rate-schedules-ema-quiz.md) ·
[quiz paper and answer key](../quizzes/17-generalization-quiz.md)

**Where the data comes from.** The purple-titled charts are the quiz's own answer runs. Slides 36 and 37 show charts from an Assignment 6
report. Slides 5, 11, 14, 33 and 45 (right) reproduce figures from published papers, named where the slide or another lecture names them.

## Contents

| Slides | Section |
| ------ | ------- |
| 1–2 | Title and retrospective |
| 3–8 | Problem 1: expert count and attention residuals |
| 9–17 | Problem 2: dropout, ensembles and stochastic depth |
| 18–23 | Problem 3: fine-tuning from four initializations |
| 24–30 | Problem 4: learning-rate schedules |
| 31–38 | Problem 5: batch size and optimizers |
| 39–47 | Problem 6: EMA, sharpness and loss |
| 48–55 | Problem 7: ranking the six packages |
| 56 | Announcements |

---

## Slide 1 — Quiz 6 - Generalization

Quiz 6 - Generalization

11/19

## Slide 2 — DNA + Generalization retrospective

- Absolute loss diffs are smaller, loss is much higher variance (quiz answers have seed replication)
- Generalization has a lot of interaction with previous problem material
- Otherwise, hopefully felt a lot like standard language model pre-training
- Many of the assignment/quiz problems are unknown to literature. Be proud of yourself for whatever happens!

## Slide 3 — Problem 1 - Architecture

1a: Which plot best captures loss as a function of expert count?

**Figure**, pasted from the quiz paper: four panels, A to D, each with one purple series. y "Validation NLL", linear, ticks 1.260, 1.265 and
1.270; x "Experts per MLP", logarithmic, ticks 1, 2, 3, 4, 6, 8. A dashed grey line marks the one-expert loss, 1.2619, in every panel. Values
about:

| Panel | 1 | 2 | 3 | 4 | 6 | 8 |
| --- | --- | --- | --- | --- | --- | --- |
| A | 1.2619 | 1.2601 | 1.2587 | 1.2577 | 1.2572 | 1.2574 |
| B | 1.2619 | 1.2638 | 1.2664 | 1.2690 | 1.2698 | 1.2704 |
| C | 1.2619 | 1.2639 | 1.2665 | 1.2690 | 1.2684 | 1.2675 |
| D | 1.2619 | 1.2623 | 1.2617 | 1.2624 | 1.2621 | 1.2626 |

## Slide 4 — Problem 1 - Architecture

![Slide 4 — Problem 1 - Architecture](../images/17-dropout-learning-rate-schedules-ema-quiz/slide-4.jpg)

Answer: Option B

**Figure**: the four panels of slide 3 with a black box around panel B, in which the loss rises with every added expert, from 1.2619 with one to
about 1.2704 with eight.

## Slide 5 — Problem 1 - Architecture

Reasoning: As discussed in lecture, MoE’s with no additional regularization have trouble in data-constrained regime due to overfitting

**Figure**, titled "No Dropout": the left panel of the figure on Lecture 11's slide 60, which cites it as Jha et al., 2026
([Lecture 11 slides](16-compression-description-length-generalization.md#slide-60--mixture-of-experts-data-repetition), where the image, the legend and
all the values are). y "Common Crawl CE (↓)", ticks 5, 6, 7, logarithmic; x "Repetition Rate" at 1, 2, 4, 8, 16, 32. Seven series from dark
purple (dense, solid) to light green (sparsest mixture, dashed). This page shows no legend. Up to a repetition rate of 8 the sparser the mixture the
lower the loss; at 32 the order is reversed, from about 5.3 for the dense model to about 7.0 for the sparsest one plotted there.

*Printed slip:* "MoE’s" as a plural.

## Slide 6 — Problem 1 - Architecture

1b: Does attention residuals improve, hurt, or maintain the loss?

Pasted from the quiz paper: Question 1(b), "Attention Residuals (6 points)"; the text is in the
[quiz file](../quizzes/17-generalization-quiz.md#q1--architecture-easy-12-points).

## Slide 7 — Problem 1 - Architecture

![Slide 7 — Problem 1 - Architecture](../images/17-dropout-learning-rate-schedules-ema-quiz/slide-7.jpg)

Answer: L_AttnRes < L_dense

**Figure**, "Q1(b): Attention Residuals improve loss", subtitle "Answer: < | mean loss change -0.001582". Two panels.

*Left.* y "Validation NLL", linear, 1.2595 to 1.2625. Two categories, each with a mean, an error bar and three seeds joined by grey lines:
"Dense d8" (red), mean **1.261790**, seeds at about 1.2628, 1.2617 and 1.2609; "Attention Residuals" (purple), mean **1.260208**, seeds at about
1.2610, 1.2598 and 1.2598. The loss falls for every seed.

*Right.* "Gray band: equality at ±0.001". x "Left loss − right loss (NLL)", −0.004 to 0.002. The mean difference, −0.0016, lies outside the
band; its interval runs from about −0.0027 to −0.0004, so it overlaps the band but not zero.

Caption: "Three matched seeds; unchanged default d8 recipe. Horizontal bars, where available: paired 95% CI. Grading uses the mean difference and
the ±0.001 rule."

## Slide 8 — Problem 1 - Architecture

Reasoning: For architecture, interventions that don’t affect description length or program runtime generally transfer between compute and
data-efficient regimes. For example, Transformer is likely better than RNN in both

## Slide 9 — Problem 2 - Stochastic regularization

2ai + 2aii: Does dropout improve a {single model, 10 ensemble}

Pasted from the quiz paper: Question 2(a), parts (i) and (ii); see the
[quiz file](../quizzes/17-generalization-quiz.md#q2--stochastic-regularization-medium-20-points).

## Slide 10 — Problem 2 - Stochastic regularization

![Slide 10 — Problem 2 - Stochastic regularization](../images/17-dropout-learning-rate-schedules-ema-quiz/slide-10.jpg)

Answer: Dropout improves a single model but not an ensemble

**Figure**, "Q2(a)(i–ii): Ensembling with and without dropout", subtitle "d8; 32 epochs; LR 0.003; WD 3.2; batch 64; linear LR decay". y
"Validation NLL", linear, 1.254 to 1.262; x "Ensemble members, K", logarithmic, 1 to 10. Two series of dots with dashed fits; the printed fits are

- No dropout (red): $L(K) = 1.252815 + 0.009189\thinspace K^{-1.018}$
- Attention dropout 0.05 (purple): $L(K) = 1.252549 + 0.006781\thinspace K^{-1.010}$

| K | 1 | 2 | 3 | 4 | 5 | 6 | 8 | 10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| No dropout | 1.2620 | 1.2574 | 1.2558 | 1.2551 | 1.2546 | 1.2543 | 1.2539 | 1.2537 |
| Attention dropout 0.05 | 1.2593 | 1.2559 | 1.2548 | 1.2542 | 1.2539 | 1.2537 | 1.2534 | 1.2532 |

Printed on the chart: "Dropout gain at K = 1: 0.00268" and "Dropout gain at K = 10: 0.00048".

Caption: "Each K averages all subsets of the same ten-model bank; the original selection seed is included. The quiz’s independent five-seed K = 1
dropout gain is 0.00284. Fits describe finite-K trends; limits are extrapolations."

## Slide 11 — Problem 2 - Stochastic regularization

![Slide 11 — Problem 2 - Stochastic regularization](../images/17-dropout-learning-rate-schedules-ema-quiz/slide-11.jpg)

Reasoning: Dropout and ensembling contribute to the same form of regularization (in fact, they were motivated as such) and are unlikely to
compose.

Empirically seen that dropout performs a worse version of ensembling [[Lakshminarayanan et al, 2016]](https://arxiv.org/abs/1612.01474)

**Figure**, from that paper, titled "NLL": y linear, 0.02 to 0.14; x "Number of nets", 0 to 15. Four series, values about:

| Series | 1 net | 2 | 5 | 10 | 15 |
| --- | --- | --- | --- | --- | --- |
| Ensemble (red) | 0.116 | 0.074 | 0.050 | 0.043 | 0.039 |
| Ensemble + R (grey) | 0.120 | 0.071 | 0.051 | 0.043 | 0.040 |
| Ensemble + AT (blue) | 0.099 | 0.063 | 0.044 | 0.036 | 0.034 |
| MC dropout (green) | 0.110 | 0.087 | 0.073 | 0.066 | 0.063 |

MC dropout, which averages predictions over random dropout masks of one network, levels off far above the ensembles. The slide does not expand
"R" and "AT".

## Slide 12 — Problem 2 - Stochastic regularization

1aiii: Can you ensemble dropout masks for better loss?

Pasted from the quiz paper: Question 2(a)(iii), "Inference masks (4 points)".

*Printed slip:* "1aiii" is Question 2(a)(iii).

## Slide 13 — Problem 2 - Stochastic regularization

![Slide 13 — Problem 2 - Stochastic regularization](../images/17-dropout-learning-rate-schedules-ema-quiz/slide-13.jpg)

Answer: No, =

**Figure**, "Q2(a)(iii): Ensembling inference dropout masks", subtitle "Attention dropout 0.05; fixed weights; d8; 32 epochs; LR 0.003; WD 3.2;
batch 64; linear LR decay". y "Validation NLL", linear, 1.2585 to 1.2615; x "Inference dropout masks, M", logarithmic, 1 to 64.

- *Mask ensemble (three-model mean)*, purple dots with a dashed fit, $L(M) = 1.258784 + 0.001837\thinspace M^{-0.993}$: about 1.2606 with one mask,
  1.2597 with 2, 1.2593 with 4, **1.259158** with 5 (printed, ringed in red), 1.2590 with 8, 1.2589 with 16, 1.2588 with 32 and 1.2588 with 64.
- *Standard inference (dropout off): 1.259339*, a dotted red horizontal line. The mask ensemble crosses below it between 2 and 4 masks.
- Three faint curves, one per trained model, run parallel to the mean, the highest from about 1.2613 to 1.2595 and the lowest from about 1.2601
  to 1.2582.

Printed: "M = 5: 1.259158. Gain vs standard: 0.000181".

Caption: "Three trained checkpoints; faint curves show individual seeds. Average predictive probabilities before NLL. Four partitions of a 64-mask
bank per checkpoint; M = 5 uses 12 groups per partition. Fit limit is extrapolated."

## Slide 14 — Problem 2 - Stochastic regularization

![Slide 14 — Problem 2 - Stochastic regularization](../images/17-dropout-learning-rate-schedules-ema-quiz/slide-14.jpg)

Reasoning: Dropout at inference time is intuitively the same as weight average of all potential masks. As long as all of the masks are in the same
basin, dropout is already aggregating all of the solutions

**Figure**, not credited on the slide: two drawings of one unit with an incoming arrow and four outgoing arrows. "(a) At training time": the
unit is "Present with probability $p$" and its outgoing weights are $\mathbf{w}$. "(b) At test time": the unit is "Always present" and its
outgoing weights are $p\mathbf{w}$. Here $p$ is the probability of *keeping* the unit, not of dropping it.

## Slide 15 — Problem 2 - Stochastic regularization

2b: Does stochastic depth compose with dropout or ensembling?

Pasted from the quiz paper: Question 2(b), "Stochastic depth (8 points)", with the update rule
$h \leftarrow h + \frac{m}{1 - p_i} f(h)$; the full text is in the
[quiz file](../quizzes/17-generalization-quiz.md#q2--stochastic-regularization-medium-20-points).

## Slide 16 — Problem 2 - Stochastic regularization

![Slide 16 — Problem 2 - Stochastic regularization](../images/17-dropout-learning-rate-schedules-ema-quiz/slide-16.jpg)

Answer: Neither, =, =

**Left figure**, "Q2(b)(i): Stochastic depth adds no loss win over dropout", subtitle "Answer: = | mean loss change +0.000833". Left panel, y
"Validation NLL", 1.2590 to 1.2610: "Dropout only" **1.259436**, "SD + dropout" **1.260270**. Right panel, "Gray band: equality at ±0.001", x
"Left loss − right loss (NLL)": the mean, +0.0008, is inside the band; its interval runs from about −0.0004 to +0.0021. Caption: "Five matched
training seeds; attention dropout 0.05, stochastic-depth maximum 0.05. Horizontal bars, where available: paired 95% CI. Grading uses the mean
difference and the ±0.001 rule."

**Right figure**, "Q2(b)(ii): Stochastic depth adds no loss win at K=5", subtitle "Answer: = | mean loss change +0.000098". Left panel, y
"Validation NLL", 1.25425 to 1.25575: "No SD K=5" **1.254899**, "SD K=5" **1.254998**. Right panel, same axes as before: one point just right of zero,
without an interval. Caption: "Each point is a five-model probability ensemble; attention dropout is off. Horizontal bars, where available: paired
95% CI. Grading uses the mean difference and the ±0.001 rule."

## Slide 17 — Problem 2 - Stochastic regularization

![Slide 17 — Problem 2 - Stochastic regularization](../images/17-dropout-learning-rate-schedules-ema-quiz/slide-17.jpg)

Reasoning: Stochastic depth is a dropout-like augmentation. Similar to how dropout doesn’t compose strongly with ensembling, stochastic depth
doesn’t additionally compose with dropout and ensembling

**Left figure**, "Q2(b)(i): Stochastic depth × attention dropout", subtitle "d8; 32 epochs; LR 0.003; WD 3.2; batch 64; linear LR decay". Bars, y
"Validation NLL (zoomed axis)", 1.258 to 1.266, with five seeds as dots:

| | No stochastic depth (red) | Stochastic depth, maximum 0.05 (purple) |
| --- | --- | --- |
| No dropout | 1.262276 | 1.260477 |
| Attention dropout 0.05 | 1.259436 | 1.260270 |

Printed: "SD − no SD: -0.001799 without dropout; +0.000833 with dropout". Caption: "Five matched training seeds (2042–2046); bars show means, dots
show seeds, error bars show ±1 seed SD. Inference disables dropout and stochastic depth. With dropout, SD changes mean loss by less than 0.001
(quiz answer: =)."

**Right figure**, "Q2(b)(ii): Stochastic depth and ensemble scaling", subtitle "No attention dropout; d8; 32 epochs; LR 0.003; WD 3.2; batch 64;
linear LR decay". y "Validation NLL", 1.254 to 1.262; x "Ensemble members, K", 1 to 5, logarithmic. The printed fits are

- No stochastic depth (red): $L(K) = 1.253152 + 0.009124\thinspace K^{-1.026}$
- Stochastic depth, maximum 0.05 (purple): $L(K) = 1.253676 + 0.006801\thinspace K^{-1.017}$

| K | 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- |
| No stochastic depth | 1.2623 | 1.2576 | 1.2561 | 1.2553 | 1.2549 |
| Stochastic depth | 1.2605 | 1.2570 | 1.2559 | 1.2553 | 1.2550 |

Printed: "SD − no SD at K = 1: -0.00180" and "SD − no SD at K = 5: +0.00010". The curves meet at four members. Caption: "All subsets of the same
five-member bank per recipe; matched seeds 2042–2046, excluding selection seed 1042. Average predictive probabilities before NLL. K = 5 is within
the 0.001 equality band; fitted limits are extrapolations."

## Slide 18 — Problem 3 - Fine-tuning

3a: Which pre-trained initialization benefits from the lowest learning rate?

Pasted from the quiz paper: Question 3(a), "Fine-tuning LR (6 points)"; see the
[quiz file](../quizzes/17-generalization-quiz.md#q3--fine-tuning-with-few-samples-easy-12-points).

## Slide 19 — Problem 3 - Fine-tuning

![Slide 19 — Problem 3 - Fine-tuning](../images/17-dropout-learning-rate-schedules-ema-quiz/slide-19.jpg)

Answer: Related DNA pre-training

**Figure**, "Q3(a): Related DNA benefits from the smallest LR", subtitle "Best tested LRs: related DNA 1e−5; DCLM 1e−4; noise 1e−3; scratch 1e−2".
Four panels, y "Validation NLL" with a scale of its own in each, x the learning rate. Red rings mark the minima. Values about:

| Initialization | 1e−5 | 1e−4 | 1e−3 | 1e−2 | Best |
| --- | --- | --- | --- | --- | --- |
| Related DNA (purple) | 1.25 | 1.35 | 2.85 | 1.30 | 1e−5 |
| Scratch (red) | 1.345 | 1.311 | 1.317 | 1.299 | 1e−2 |
| Nucleotide noise (green) | 1.414 | 1.359 | 1.309 | 1.319 | 1e−3 |
| DCLM (blue) | 1.332 | 1.303 | 1.362 | 1.309 | 1e−4 |

Faint lines show the three seeds. They spread widely for DCLM at 1e−3 (from about 1.32 to 1.39).

Caption: "3k sequences; 16 passes of full fine-tuning; three matched seeds and subsets. Each panel has its own loss scale. Red rings mark the
accepted LR minima."

## Slide 20 — Problem 3 - Fine-tuning

![Slide 20 — Problem 3 - Fine-tuning](../images/17-dropout-learning-rate-schedules-ema-quiz/slide-20.jpg)

Reasoning: The related DNA pre-training has the most useful features for the fine-tuning task. Intuitively, larger learning rate might be more
damaging to helpful features from pre-training

**Figure**, "Earlier fine-tuning learning-rate sweep", subtitle "30k sequences; 16 full passes; WD 3.2; batch 64; linear LR decay". y "Terminal
validation NLL", linear, 1.23 to 1.30; x "Peak fine-tuning learning rate", logarithmic, 1e−5 to 1e−2. Red rings mark the minima. Values about:

- Related DNA (purple, "best tested LR 1e-05"): 1.236 near 3e−6, **1.229** at 1e−5, 1.240 at 3e−5.
- DCLM (blue, "best tested LR 0.001"): 1.291 near 3e−4, 1.263 at 1e−3, 1.264 at 3e−3, 1.279 at 9e−3.
- Nucleotide noise (green, "best tested LR 0.001"): 1.266 near 3e−4, 1.264 at 1e−3, 1.266 at 3e−3.
- Scratch (red, "best tested LR 0.001"): 1.284 near 3e−4, 1.264 at 1e−3, 1.265 at 3e−3, 1.280 at 1e−2, 1.289 at 3e−2.

Caption: "Earlier single-seed evidence (seed 42); red rings mark tested minima. Scratch uses the original AdamW controls. This is the earlier
30k-sequence study; the current Q3(a) uses 3k sequences and three matched seeds."

## Slide 21 — Problem 3 - Fine-tuning

3b: What is the best initialization for 30 samples and 30,000 samples?

Pasted from the quiz paper: Question 3(b), "Initialization (6 points)", with its empty answer table.

## Slide 22 — Problem 3 - Fine-tuning

![Slide 22 — Problem 3 - Fine-tuning](../images/17-dropout-learning-rate-schedules-ema-quiz/slide-22.jpg)

Answer: 30 samples prefers nucleotide noise, 30,000 samples prefers scratch

**Figure**, "Q3(b): Noise wins at 30 samples; scratch wins at 30k", subtitle "Fixed fine-tuning LR 0.003; 16 full fine-tuning passes". Two panels, y
"Terminal validation NLL", with printed means:

| Initialization | 30 sequences | 30,000 sequences |
| --- | --- | --- |
| Scratch (red) | 1.682180 | **1.263640** |
| Noise (green) | **1.399301** | 1.267640 |
| DCLM (blue) | 2.416366 | 1.264859 |

The left axis runs from 1.0 to 3.5, the right one from 1.262 to 1.270. At 30 sequences DCLM's seeds range from about 1.64 to 3.08, and the noise
model's three seeds coincide.

Caption: "Three matched seeds/subsets. Points are means, faint dots are seed results, error bars are ±1 SD. Red rings: full credit within 0.001 of
the lowest mean; panels have different loss scales."

## Slide 23 — Problem 3 - Fine-tuning

Reasoning: At zero samples, nucleotide noise is best because it gets the frequency of tokens correct, surpassing the other models. However, with
more fine-tuning, preferable to start from scratch since both sets of features are useless

Lesson: Lower pre-training loss doesn’t imply lower fine-tuning loss when unmatched

## Slide 24 — Problem 4 - Learning rate schedules

4a: At the default LR, which schedule should we use at each epoch count?

Pasted from the quiz paper: Question 4(a), "Default LR (10 points)", with its empty answer table.

## Slide 25 — Problem 4 - Learning rate schedules

![Slide 25 — Problem 4 - Learning rate schedules](../images/17-dropout-learning-rate-schedules-ema-quiz/slide-25.jpg)

Answer: At the default LR, Linear -> Linear -> 50% -> 20% -> 20% (10%)

**Figure**, "Q4(a): Default peak LR 0.003", subtitle "Red rings mark every full-credit choice at each horizon". y "Terminal validation NLL", linear,
1.26 to 1.38; x "Training horizon (epochs)", logarithmic. Values about (full-credit choices in bold):

| Schedule | 16 | 32 | 64 | 128 | 256 |
| --- | --- | --- | --- | --- | --- |
| Constant (red) | 1.2985 | 1.2927 | 1.2903 | 1.2897 | 1.2909 |
| 5% (orange) | 1.282 | 1.278 | 1.274 | 1.272 | 1.269 |
| 10% (purple) | 1.280 | 1.275 | 1.271 | 1.269 | **1.266** |
| 20% (green) | 1.276 | 1.270 | 1.268 | **1.265** | **1.265** |
| 50% (grey) | 1.270 | 1.266 | **1.263** | 1.268 | 1.294 |
| Linear (blue) | **1.263** | **1.261** | 1.269 | 1.301 | 1.380 |

Percentages are the share of the updates after warmup spent decaying (warmup-stable-decay, WSD).

Caption: "16: Linear; 32: Linear; 64: 50%; 128: 20%; 256: 10%/20%. Student-facing LR grid only; full credit is within 0.001 of best."

## Slide 26 — Problem 4 - Learning rate schedules

Reasoning: Constant and WSD require lower learning rates, bad for low epochs.

At higher epochs, linear overfits significantly but WSD has higher LR ⇒ lower sharpness ⇒ lower overfitting

**Figure**: the chart of slide 25, unchanged.

## Slide 27 — Problem 4 - Learning rate schedules

4b: At tuned LR, which schedule should we use at each epoch count?

Pasted from the quiz paper: Question 4(b), "Tuned LR (10 points)", with its empty answer table.

## Slide 28 — Problem 4 - Learning rate schedules

![Slide 28 — Problem 4 - Learning rate schedules](../images/17-dropout-learning-rate-schedules-ema-quiz/slide-28.jpg)

Answer: 5% (10%) -> 5% (20%) -> 5% (10%) -> 5% -> Constant (5%)

**Figure**, "Q4(b): LR tuned separately at each horizon", subtitle "Red rings mark every full-credit choice at each horizon". y "Terminal validation
NLL", linear, 1.256 to 1.272; x "Training horizon (epochs)", logarithmic. Values about (full-credit choices in bold):

| Schedule | 16 | 32 | 64 | 128 | 256 |
| --- | --- | --- | --- | --- | --- |
| Constant (red) | 1.2657 | 1.2632 | 1.2627 | 1.2621 | **1.2627** |
| 5% (orange) | **1.2576** | **1.2587** | **1.2571** | **1.2565** | **1.2632** |
| 10% (purple) | **1.2581** | 1.2600 | **1.2573** | 1.2633 | 1.2656 |
| 20% (green) | 1.2612 | **1.2594** | 1.2635 | 1.2650 | 1.2651 |
| 50% (grey) | 1.2612 | 1.2660 | 1.2630 | 1.2683 | 1.2688 |
| Linear (blue) | 1.2627 | 1.2608 | 1.2693 | 1.2674 | 1.2727 |

Caption: "16: 5%/10%; 32: 5%/20%; 64: 5%/10%; 128: 5%; 256: Constant/5%. Printed LR grid; means of terminal validation losses; full credit within
0.001 of best."

## Slide 29 — Problem 4 - Learning rate schedules

Reasoning: After tuning learning rate, WSD can use smaller learning rates to do better

**Table**, "Q4(b): Chosen peak learning rates", subtitle "Printed LR grid: 0.0001, 0.0003, 0.001, 0.003, 0.01" (purple cells, here in bold, are
"schedules within 0.001 of the row’s best"):

| Epochs | Constant | WSD 5% | WSD 10% | WSD 20% | WSD 50% | Linear |
| --- | --- | --- | --- | --- | --- | --- |
| 16 | 0.0003 | **0.0003** | **0.0003** | 0.0003 | 0.001 | 0.003 |
| 32 | 0.0003 | **0.0003** | 0.001 | **0.001** | 0.003 | 0.003 |
| 64 | 0.0003 | **0.001** | **0.001** | 0.001 | 0.003 | 0.003 |
| 128 | 0.0003 | **0.001** | 0.001 | 0.003 | 0.003 | 0.01 |
| 256 | **0.0003** | **0.001** | 0.003 | 0.003 | 0.01 | 0.01\* |

Caption: "Select the LR with the lowest completed-seed mean NLL per schedule/horizon. Purple: schedules within 0.001 of the row’s best. \* Linear at
256 epochs is tentative (2/3 seeds at selected LR); other displayed LRs have three seeds. Excludes internal 1/3000 checks."

## Slide 30 — Problem 4 - Learning rate schedules

Reasoning: With tuned learning rate, constant can continue training at low sharpness without overfitting

However, we know that decay is helpful to get to the bottom of the valley. Therefore, minimal decay is good

**Figure**: the chart of slide 28, unchanged.

## Slide 31 — Problem 5 - Optimization

![Slide 31 — Problem 5 - Optimization](../images/17-dropout-learning-rate-schedules-ema-quiz/slide-31.jpg)

5a: Which of the following best captures batch size tradeoffs?

Pasted from the quiz paper: Question 5(a), "Batch size (6 points)", with its figure: six panels, A to F, each with one purple series. y "Terminal
validation NLL", linear, ticks 1.25, 1.30, 1.35; x "Effective batch size (sequences)", logarithmic. A dashed grey line marks the batch-64 loss, about 1.262,
in every panel. Values about:

| Panel | 16 | 64 | 256 | 1,024 | 4,096 |
| --- | --- | --- | --- | --- | --- |
| A | 1.287 | 1.262 | 1.256 | 1.289 | 1.382 |
| B | 1.262 | 1.262 | 1.264 | 1.270 | 1.294 |
| C | 1.262 | 1.262 | 1.270 | 1.296 | 1.389 |
| D | 1.355 | 1.262 | 1.236 | 1.228 | 1.228 |
| E | 1.269 | 1.262 | 1.270 | 1.296 | 1.389 |
| F | 1.262 | 1.262 | 1.262 | 1.261 | 1.262 |

C and E differ only at batch 16.

## Slide 32 — Problem 5 - Optimization

![Slide 32 — Problem 5 - Optimization](../images/17-dropout-learning-rate-schedules-ema-quiz/slide-32.jpg)

Answer: Option C

**Figure**, "Q5(a): Batch-size tradeoff — answer C", subtitle "LR and WD both scale as sqrt(B / 64); fixed 32-epoch data exposure". y "Terminal
validation NLL", linear, 1.26 to 1.40; x "Batch size (sequences)", logarithmic. "Mean: choice C" (purple): about 1.262 at 16, 1.262 at 64, 1.270 at
256, 1.296 at 1,024 and 1.390 at 4,096. The two runs behind it, "Original" (light blue) and "Replication" (light green), nearly coincide except at
4,096, about 1.395 and 1.385.

Caption: "Each mean averages the original and seed-replicated settings. B16 and B64 are close; this comparison transfers hyperparameters and does not
separately tune each batch size."

## Slide 33 — Problem 5 - Optimization

![Slide 33 — Problem 5 - Optimization](../images/17-dropout-learning-rate-schedules-ema-quiz/slide-33.jpg)

Reasoning: We know that reducing batch size while fixing tokens is generally a good intervention. A, C, E are all somewhat close. C better captures
the fact that there’s no regret from further reducing batch size.

**Figure**, not credited on the slide: y "Validation loss", linear, 3.6 to 4.8; x "Batch size", logarithmic. It resembles the chart of Marek et al. that
Lecture 3 (slide 27) and Lecture 11 (slide 77) show, with the same four optimizers, but its values and axis label differ. Values about:

| Series | 1 | 4 | 16 | 64 | 256 | 1024 | 4096 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SGD (blue) | 3.82 | 4.11 | 4.54 | off chart | off chart | off chart | off chart |
| Adafactor (orange) | 3.69 | 3.74 | 3.75 | 3.82 | 4.00 | 4.57 | off chart |
| Adam (green) | 3.69 | 3.73 | 3.73 | 3.73 | 3.75 | 3.94 | off chart |
| Muon (red) | 3.66 | 3.66 | 3.70 | 3.71 | 3.73 | 3.81 | 4.28 |

## Slide 34 — Problem 5 - Optimization

5b: What optimizer is best between Muon, SAM, and AdamH?

Pasted from the quiz paper: Question 5(b), "Optimizers (6 points)".

## Slide 35 — Problem 5 - Optimization

![Slide 35 — Problem 5 - Optimization](../images/17-dropout-learning-rate-schedules-ema-quiz/slide-35.jpg)

Answer: Muon < SAM < AdamH

**Figure**, "Q5(b): Muon < SAM < AdamH", subtitle "Only the printed five-LR grid enters this answer; strict numerical mean ranking". Two panels.

*Left.* y "Terminal validation NLL", linear, 1.26 to 1.36; x "Peak learning rate". One seed. Values about:

| Optimizer | .001 | .003 | .01 | .03 | .1 |
| --- | --- | --- | --- | --- | --- |
| M: Muon (purple) | 1.297 | 1.260 | 1.263 | 1.281 | 1.292 |
| S: SAM (green) | 1.269 | 1.264 | 1.286 | 1.294 | 1.325 |
| H: AdamH (orange) | omitted | omitted | 1.358 | 1.272 | 1.279 |

*Right.* y "Selected-LR mean validation NLL", with printed values, three seeds each: Muon **1.260218** (LR 0.003), SAM **1.263687** (LR 0.003), AdamH
**1.271780** (LR 0.03).

Caption: "Five-LR screen: one seed; selected-LR comparison: three matched seeds. AdamH’s 0.001/0.003 points omitted from display. Selected LR: Muon
0.003; SAM 0.003; AdamH 0.03. Error bars: ±1 seed SD. Selection still uses the full printed LR grid."

## Slide 36 — Problem 5 - Optimization

![Slide 36 — Problem 5 - Optimization](../images/17-dropout-learning-rate-schedules-ema-quiz/slide-36.jpg)

Reasoning: From assignment, you likely found that though AdamH obtains most of the benefit of tuning weight decay, it still lags behind AdamW
baseline

**Figure**, two charts from an Assignment 6 report. *Left*, bars, y "Validation NLL", 1.250 to 1.425, printed values: "AdamW WD0.1" (grey) 1.4057,
"AdamW WD3.2" (red) 1.2627, "Hyperball LR tuned" (purple) 1.2665. *Right*, y "Validation NLL", 1.2625 to 1.2825; x "Hyperball LR", logarithmic:
about 1.283 at 0.024, 1.273 at 0.03, 1.268 at 0.0375, **1.2665** at 0.047 (ringed) and 1.267 at 0.059, against a dashed red line, "WD 3.2 AdamW", at
about 1.2627.

The slide crops off the figure's heading and footnote, which appear on no page. In the embedded image they read: "Hyperball recovers most of the
WD-tuning gain, but not all. LR-tuned Hyperball recovers 97.4% of the WD 0.1→WD 3.2 validation-loss improvement; WD 3.2 AdamW still wins." and
"Experiment: Match30k×32 epochs, B64 and seed 42. AdamW controls use LR .003 with WD 0.1/3.2. Hyperball uses no added WD, preserves Linear-tensor
Frobenius norms, and uses its ordinary Adam fallback for other tensors. Tune LR independently. Interpretation:
Fraction=(L_WD0.1−L_method)/(L_WD0.1−L_WD3.2). LR 0.046875 is bracketed by finite ×0.8/×1.25 neighbors. This fraction depends on the weak WD 0.1
control and is not an accuracy percentage. Replicated Hyperball–baseline differences are reported in the synthesis."

## Slide 37 — Problem 5 - Optimization

![Slide 37 — Problem 5 - Optimization](../images/17-dropout-learning-rate-schedules-ema-quiz/slide-37.jpg)

Reasoning: From assignment, you likely found that SAM was comparable to AdamW (maybe slightly worse or slightly better depending on noise/scenario)

**Figure**, three charts from an Assignment 6 report.

*Left.* y "Validation NLL", 1.26 to 1.34; x "Peak LR", logarithmic, points from 0.0015 to 0.03. The legend lists AdamW and SAM at weight decays 0.4 (blue), 1.6
(purple), 3.2 (green) and 6.4 (orange), without saying which optimizer is solid and which dashed. The solid lines are SAM: the solid green point at LR
0.003 equals the middle chart's value at radius 0.05, and the dashed one equals the AdamW value of slide 36. Values about:

| Series | 0.0015 | 0.003 | 0.006 | 0.01 | 0.03 |
| --- | --- | --- | --- | --- | --- |
| AdamW, WD 0.4 (dashed blue) | — | 1.332 | — | 1.264 | 1.267 |
| SAM, WD 0.4 (solid blue) | — | 1.344 | — | 1.263 | 1.271 |
| AdamW, WD 3.2 (dashed green) | 1.270 | 1.263 | 1.267 | 1.279 | 1.295 |
| SAM, WD 3.2 (solid green) | 1.261 | 1.262 | 1.282 | 1.289 | 1.289 |

At LR 0.003 there are also single points for WD 6.4 (orange, about 1.273 and 1.269) and WD 1.6 (purple, one at about 1.270, the other hidden).

*Middle.* y "Validation NLL", 1.2620 to 1.2645; x "SAM radius · LR .003,WD 3.2", logarithmic: about 1.2620 at 0.01, 1.2617 at 0.05, 1.2646 at 0.1.

*Right.* x "Paired SAM − AdamW NLL", −0.003 to 0.002, with a dashed line at zero. "Selected control": mean about −0.0007, interval about −0.0010 to
−0.0004. "Fixed control": mean about −0.0005, interval about −0.0032 to +0.0023, seeds at about −0.0014, −0.0008 and +0.0008.

The slide crops off the figure's heading and footnote, which appear on no page. In the embedded image they read: "SAM can lower loss, but its small
gain is seed-sensitive. SAM beats the seed 42-selected AdamW recipe in3/3 validation pairs, but its -0.00048 mean ΔL versus the fixed baseline has a
95% interval spanning zero." and "Experiment: SAM perturbs weights in a loss-increasing gradient direction, evaluates a gradient there, then updates
the original weights. Screen LR/WD for both optimizers and radius for SAM. Freeze the seed 42 recipe and repeat paired seeds 43/44 at 32 epochs.
Interpretation: Selected SAM: LR 0.0015,WD 3.2,rho 0.05. Selected AdamW: LR 0.003,WD 1.6. Right intervals are unadjusted Student-t95% over three
paired seeds. Compare reached loss directly; no SAM-backward-pass correction is applied."

## Slide 38 — Problem 5 - Optimization

Reasoning: We generally know Muon is better than AdamW in compute-efficient regime. Similar to Attention Residuals, many compute-efficient
improvements transfer to data-efficient regimes

## Slide 39 — Problem 6 - EMA

6a: What is the sharpness ranking between constant LR schedule, EMA, and linear?

Pasted from the quiz paper: Question 6(a), "Sharpness (6 points)"; see the
[quiz file](../quizzes/17-generalization-quiz.md#q6--ema-sharpness-and-generalization-hard-12-points).

## Slide 40 — Problem 6 - EMA

![Slide 40 — Problem 6 - EMA](../images/17-dropout-learning-rate-schedules-ema-quiz/slide-40.jpg)

Answer: EMA is flattest, constant is middle, learning rate decay is sharpest

**Figure**, "Q6(a): EMA < constant LR < linear decay", subtitle "A3 Adam-preconditioned sharpness at 32 epochs, peak LR 0.003". y "Largest eigenvalue
of Adam-preconditioned Hessian", **logarithmic**, about 5,000 to 150,000. Printed means:

- E: constant + EMA (purple) **6,832**, seeds at about 5,900, 6,700 and 7,900;
- C: constant (red) **15,467**, seeds at about 12,000, 13,700 and 20,700;
- L: linear (blue) **100,962**, seeds close together.

Grey lines join each seed's three values; every one rises from E to C to L.

Caption: "Three matched seeds; error bars ±1 seed SD. D = sqrt(v-hat) + epsilon. Constant and EMA weights use the same raw-trajectory Adam moments. The
loss tie rule does not apply."

## Slide 41 — Problem 6 - EMA

Reasoning: Intuitive that linear decay would increase sharpness since it lowers learning rate.

EMA is *different* from linear decay: It tracks the bottom of current region without entering a sharper region

## Slide 42 — Problem 6 - EMA

6b: What schedule and epoch count should we use?

Pasted from the quiz paper: Question 6(b), "Loss with LR tuning (6 points)", with its table of six options.

## Slide 43 — Problem 6 - EMA

![Slide 43 — Problem 6 - EMA](../images/17-dropout-learning-rate-schedules-ema-quiz/slide-43.jpg)

Answer: Worst is linear with 256 epochs (F), best is EMA with 256 epochs (D)

**Figure**, "Q6(b): LR-tuned validation loss", subtitle "Best: D (EMA, 256 epochs); exact β = 0.99; LR grid: 0.0001, 0.0003, 0.001, 0.003". Bars, y
"Validation NLL (zoomed axis)", 1.250 to 1.425, with printed values, three seeds each:

| Option | Loss | Chosen LR |
| --- | --- | --- |
| A: constant, 32 epochs (red) | 1.263203 | 0.0003 |
| B: constant, 256 epochs (red) | 1.262741 | 0.0003 |
| C: EMA, 32 epochs (purple) | 1.255432 | 0.0003 |
| D: EMA, 256 epochs (purple) | **1.252932** | 0.0003 |
| E: linear, 32 epochs (blue) | 1.260802 | 0.003 |
| F: linear, 256 epochs (blue) | **1.379972** | 0.003 |

F's error bar, about 1.365 to 1.395, is the only large one. Caption: "Measured terminal losses; error bars show ±1 seed SD when n ≥ 2. WD 3.2; 30k
training sequences. LR selected separately for each recipe and horizon; n is the number of seed results averaged."

## Slide 44 — Problem 6 - EMA

Reasoning: We know from earlier that linear learning rate schedule overfits when training for too long

## Slide 45 — Problem 6 - EMA

![Slide 45 — Problem 6 - EMA](../images/17-dropout-learning-rate-schedules-ema-quiz/slide-45.jpg)

Reasoning: EMA maintains flatness while also getting to the basin and does much better. Interestingly, its loss improves a lot more with epoch count
than constant (similar to how LR decay generally has better slope than constant LR)

**Left figure**, "Q6(b): Constant LR with and without EMA", the first four bars of slide 43 on a finer axis (1.252 to 1.266): constant 1.263203 at 32
epochs and 1.262741 at 256; EMA 1.255432 at 32 epochs and 1.252932 at 256; all at LR 0.0003 with three seeds.

**Right figure**, not credited on this slide: the chart of Lecture 5's slide 44, which cites it as Hägele et al., 2024. "Validation (210M)", y
"Perplexity", 15 to 35; x "Steps", 0 to about 45,000. Three cosine schedules, of 22k, 33k and 44k steps (reds), end at about 18.7, 17.7 and 17.3. One
long run at a high learning rate (dark blue) stays above them, and cooldowns started from it for 22k, 33k and 44k steps (blues) drop to almost the same end
points, about 18.7, 17.8 and 17.2.

## Slide 46 — Problem 6 - EMA

![Slide 46 — Problem 6 - EMA](../images/17-dropout-learning-rate-schedules-ema-quiz/slide-46.jpg)

Reasoning: EMA seems a lot more effective at handling data-efficient regime relative to all the schedules we tried in earlier question
[[Izmailov et al, 2018]](https://arxiv.org/abs/1803.05407)

**Figure**, "Tuned learning-rate schedules and EMA", subtitle "LR selected separately per recipe and horizon; d8; 30k sequences; WD 3.2". y "Terminal
validation NLL", linear, 1.255 to 1.270; x "Training horizon (epochs)", logarithmic. The six schedules of slide 28, with the same values, and a dashed
black line, "Constant + EMA (β = 0.99)", with two measured points printed as **1.25543** at 32 epochs and **1.25293** at 256 (both LR 0.0003, three seeds).
Both lie below every schedule at every horizon.

Caption: "Schedules: printed five-LR grid; EMA: Q6 four-LR grid (omits 0.01). Points show mean terminal validation losses. EMA is measured at 32/256
epochs; error bars: ±1 seed SD."

## Slide 47 — Problem 6 - EMA

Leads us into our final question…

**Figure**: the chart of slide 46, unchanged.

## Slide 48 — Problem 7 - Everything

7: What is the mega ranking?

Pasted from the quiz paper: the table of six packages of Question 7; see the
[quiz file](../quizzes/17-generalization-quiz.md#q7--rank-the-packages-hard-12-points).

## Slide 49 — Problem 7 - Everything

Answer: We’ll reveal one position at a time

**Figure**: the chart of slide 55 with every row covered; only the x axis, "Validation NLL", 1.23 to 1.27, shows.

## Slide 50 — Problem 7 - Everything

6th place: Q1. Best MoE expert count is 1, so this option corresponds to our AdamW baseline

**Figure**: slide 55's chart, bottom row only: "Q1: best MoE (1 expert)", 1.261844, n=5.

## Slide 51 — Problem 7 - Everything

5th place: Q5. Muon is an improvement over our standard optimizer in this setting

**Figure**: adds "Q5: Muon", 1.260218, n=3.

## Slide 52 — Problem 7 - Everything

4th place: Q2. The regularization from attention dropout designed for data-constrained regime improves loss more than Muon

**Figure**: adds "Q2: attention dropout 0.05", 1.259436, n=5.

## Slide 53 — Problem 7 - Everything

3rd place: Q4. Tuning LR and WSD schedule provide more important sharpness regularization relative to dropout

**Figure**: adds "Q4: WSD 5%, 128 epochs", 1.256530, n=3.

## Slide 54 — Problem 7 - Everything

2nd place: Q6. As seen in Q6, EMA is a more effective way of scheduling optimization relative to WSD

**Figure**: adds "Q6: EMA, 256 epochs", 1.252932, n=3.

## Slide 55 — Problem 7 - Everything

![Slide 55 — Problem 7 - Everything](../images/17-dropout-learning-rate-schedules-ema-quiz/slide-55.jpg)

1st place: Q3. Pre-training remains supreme.

**Figure**, the complete ranking. x "Validation NLL", linear, 1.23 to 1.27; six rows with printed means and numbers of seeds, best at the top:

| Row | Loss | Seeds |
| --- | --- | --- |
| Q3: related DNA + full FT | 1.229503 | 4 |
| Q6: EMA, 256 epochs | 1.252932 | 3 |
| Q4: WSD 5%, 128 epochs | 1.256530 | 3 |
| Q2: attention dropout 0.05 | 1.259436 | 5 |
| Q5: Muon | 1.260218 | 3 |
| Q1: best MoE (1 expert) | 1.261844 | 5 |

The slide crops off the figure's heading and footnote, which appear on no page. In the embedded image they read: "Q7: 3 < 6 < 4 < 2 < 5 < 1. Separate
single-model interventions; strict numerical mean ranking" and "Q4: 5% WSD, LR 0.001, 128 epochs. Q6: option D, LR 0.0003; exact β = 0.99 for EMA.
Completed terminal checkpoints only. Error bars: ±1 seed/data-order SD. Strict ranking; no equality option or 0.001 tie rule."

## Slide 56 — Next week

We will be covering something that looks *very* different from pre-training: reinforcement learning

We will explore RL in the context of control tasks

Quiz will be 12/03

Have a good thanksgiving break, and thanks for being our students!

A small drawing of a turkey is at the bottom right.
