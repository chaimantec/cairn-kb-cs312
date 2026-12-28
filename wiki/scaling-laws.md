# Scaling laws

A *scaling law* is a regular relationship, usually a straight line on log-log axes, between a model's loss and its size, its data or its
compute. The course uses them for one practical purpose: to run cheap experiments and draw conclusions about expensive ones. Sources:
[Lecture 1](01-intro-deep-learning-by-prediction.md), [Lecture 2](02-hyperparameter-tuning-scaling-laws-debugging.md) and
[Lecture 3](04-noisy-quadratic-model-momentum-weight-decay.md); slide numbers are PDF pages. Hashimoto presents this as a summary of two CS336
lectures (Lecture 2, ≈30:16); [SEE_ALSO](../SEE_ALSO.md) says how to reach that course's knowledge base.

## Why they matter here

Large training runs cost millions, and the most expensive ones have grown about 2.7x more expensive every year (Lecture 2, slide 23, ≈27:13). Biology faces the same
problem and answers it with a ladder of model systems from cells to people. Deep learning has an advantage: its model systems can be
varied continuously, so the path from a tiny model to a huge one has no gaps (Lecture 2, slide 24, ≈28:00–28:45). A scaling law describes that path.

![Lecture 2, slide 24 — Cheap proxies to expensive realities](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-24.jpg)

*Lecture 2, slide 24 — biology's version of the problem: the drug pipeline, and a ladder of model systems. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

They hold especially cleanly for pre-training loss, one reason the course studies [pre-training](pretraining.md). Post-training and vision have
usable relationships too, but looser ones (Lecture 2, ≈34:09).

## The shape

![Lecture 2, slide 28 — Hestness et al 2017](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-28.jpg)

*Lecture 2, slide 28 — Hestness et al.: measured learning curves, and at the right the three regions of an idealized one. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

As data grows, error passes through three regions (Lecture 2, slide 28, ≈32:36–33:21):

1. **Small data:** the model can do no better than guess.
2. **Power law:** error falls along a straight line on log-log axes.
3. **Irreducible error:** the model class has absorbed what it can, and the curve flattens.

With $x$ the amount of data, the standard form for the last two is $y = c - a x^{-\alpha}$ for a score that rises, or a constant plus a
decaying power for an error that falls (Lecture 2, slides 26–28). Nothing guarantees this form. It is an empirical regularity (≈30:16).

![Lecture 2, slide 25 — Scaling laws as ‘cheap proxies’](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-25.jpg)

*Lecture 2, slide 25 — test loss against parameters for transformers of different depths: nearly one straight line on log-log axes, except for one layer. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

**Joint laws** in dataset size $n$ and model size $m$ answer whether more data or a bigger model is the better purchase (Lecture 2, slide 29, ≈34:09–34:54):

$$\text{Error} = n^{-\alpha} + m^{-\beta} + C \quad \text{(Rosenfeld et al. 2020)}, \qquad
\text{Error} = \left[ m^{-\alpha} + n^{-1} \right]^{\beta} \quad \text{(Kaplan et al. 2020)}$$

![Lecture 2, slide 29 — One important use of scaling laws](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-29.jpg)

*Lecture 2, slide 29 — joint laws: loss against data for several model sizes, and an error surface over data and model size. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

**Shape matters much less than size.** In Kaplan et al., models with a width-to-depth ratio anywhere from about 10 to 300 reach nearly the same loss, and only models with no layer or one layer fall off the common line ([Lecture 9](13-depth-vs-width-transformer-bottlenecks.md), slide 15, ≈18:46–20:18). Counting all parameters of a [mixture of experts](mixture-of-experts.md), active or not, loss
keeps falling as experts are added at the same compute (Lecture 9, slide 20). See [depth versus width](depth-versus-width.md).

## A short history

| Year | Work | What it added | Slide (Lecture 2) |
| --- | --- | --- | --- |
| 1993 | Cortes, Jackel, Solla, Vapnik and Denker, Bell Labs | extrapolate a classifier's error from small training sets | 26 |
| 2012 | Kolachina et al. | compare curve families for translation quality against data size | 27 |
| 2017 | Hestness et al. | neural networks, several tasks, and the implication that scale itself is a strategy | 28 |
| 2020 | Kaplan et al.; Rosenfeld et al. | joint laws in model and data size | 25, 29 |

## How they go wrong

**They can hold until they do not.** Marin's fit was excellent up to $3 \times 10^{20}$ FLOPs, then 0.8% and 2.5% too optimistic on two held-out
runs, and then the run at $10^{23}$ FLOPs diverged. After changes, the team's next attempt landed on its prediction (Lecture 2, slide 30, ≈35:41). Hashimoto's
summary is that scaling laws are "engineered", and nobody knows that they extend indefinitely (≈34:54–36:28).

![Lecture 2, slide 30 — Pitfalls with scaling laws](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-30.jpg)

*Lecture 2, slide 30 — Marin's scaling law: a perfect fit on the left of the dotted line, then 0.8% worse, 2.5% worse, and a diverged run. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

**They assume every point is well tuned.** The best learning rate and batch size change with scale. Get them wrong at some sizes, and the
fitted line bends for reasons that have nothing to do with scale (Lecture 2, slide 31, ≈36:28–37:15). See
[hyperparameter tuning](hyperparameter-tuning.md#the-optimum-moves-with-scale).

**They depend on what you count.** Slide 31 of Lecture 2 fits the same simulated training curves two ways. Counting total parameters, the best model size grows as
compute to the power 0.51, close to Chinchilla. Counting only non-embedding ones the exponent is 0.78, close to Kaplan. Part of a famous
disagreement was bookkeeping (≈37:15).

![Lecture 2, slide 31 — What are all the things that could fail when scaling?](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-31.jpg)

*Lecture 2, slide 31 — two ways to go wrong: the best batch size and learning rate drift with compute (top), and exponents depend on which parameters count (bottom). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

**An in-sample fit proves little.** In the [Quiz 1 review](03-basic-hyperparameter-tuning-scaling-quiz.md), Assignment 1's ladders were extended to d16. Fitted on d4–d9 only, the laws
ranked the recipes correctly, but some extrapolated badly: the constant-schedule fit lands above its d16 point and the dropout fit below
(Quiz 1 review, slide 42, ≈25:29). Fitted on every depth, all four look excellent, which is exactly why such a fit says little about the next
size up (slide 43, ≈26:16). Interventions can also bend a ladder: without QK norm at learning rate 0.006, the loss jumps from depth 8 on (slide 45).

**They can leave out a variable.** Laws in model and data size say nothing about batch size. An extension built on the
[noisy quadratic model](noisy-quadratic-model.md) adds it, and predicts losses at batch sizes where a Chinchilla-style law gives a flat line
(Lecture 3, slide 30, ≈48:57).

![Lecture 3, slide 30 — Other NQM stuff.](../raw/images/04-noisy-quadratic-model-momentum-weight-decay/slide-30.jpg)

*Lecture 3, slide 30 — a law built on the noisy quadratic model follows the loss across batch sizes, where a Chinchilla-style law predicts flat lines. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf)*

## With limited data

When the data is fixed and repeated, scaling laws change character ([Lecture 10](15-regularization-fine-tuning-limited-data.md)). On
200M tokens, with weight decay tuned at each size, loss follows $0.05/N^{1.02} + 3.43$ in the parameter count $N$: an exponent near 1,
against Chinchilla's 0.34, which is what theory predicts when one resource is finite (Lecture 10, slides 39–42, ≈26:19–27:52). Without
the tuned weight decay there is no clean law at all: the loss stalls near 3.75 (Lecture 10, slide 32). In this regime the useful number
is the law's **asymptote**, the best loss any amount of compute can buy, and recipes are compared by their asymptotes, which also
follow laws in the number of tokens (Lecture 10, slides 43 and 72). See [pre-training with limited data](data-constrained-pretraining.md).

## A scaling law for reward hacking

[Lecture 12](18-reinforcement-learning-deep-policy-gradients.md) shows one more kind of law. When a policy is optimized against a learned reward model, the true reward rises, peaks and falls along a smooth curve in the KL distance from the starting policy, and bigger reward models peak later and higher (Gao et al. 2022; Lecture 12, slide 82, ≈1:15:12–1:15:58). See [reward hacking](reward-hacking.md).

## Related pages

[Depth versus width](depth-versus-width.md) · [Mixture of experts](mixture-of-experts.md) · [Quiz 1 review](03-basic-hyperparameter-tuning-scaling-quiz.md) · [Pre-training](pretraining.md) · [Hyperparameter tuning](hyperparameter-tuning.md) · [The d8 model organism](d8-model-organism.md) ·
[µP and width scaling](mup-and-width-scaling.md), which derives how the learning rate should scale instead of fitting it ·
[Noisy quadratic model](noisy-quadratic-model.md) · [Pre-training with limited data](data-constrained-pretraining.md)
