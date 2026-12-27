# Critical points: local minima and saddle points

Gradient descent stops where the gradient is zero. Such a *critical point* may be the best solution, a worse one, or a saddle that is not a solution at all. This page explains why, in practice, nobody worries much. Source:
[Lecture 5](07-loss-landscapes-basins-river-valleys-saddle-points.md), ≈54:05–1:09:31; slide numbers are PDF pages.

## The kinds of critical point

The eigenvalues of the [Hessian](hessian-and-curvature.md) tell them apart (Lecture 5, slides 32 and 54, ≈57:11–57:59):

| Point | Eigenvalues | Index $\alpha$ (fraction negative) |
| --- | --- | --- |
| Local or global minimum | all positive | 0 |
| Saddle point | some positive, some negative | between 0 and 1 |
| Maximum | all negative | 1 |

![Lecture 5, slide 54 — Fear of local minima and saddle points](../raw/images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-54.jpg)

*Lecture 5, slide 54 — the two classic fears: getting stuck in the worse of two minima (left), or sitting on a saddle (right). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_05.pdf)*

## The argument in three steps

Kotha calls these "folklore arguments" (Lecture 5, slide 55, ≈54:51–56:25). They are mostly theory and toy models.

**1. Saddles vastly outnumber minima.** A minimum needs *every* eigenvalue to be positive. For a random matrix each one is positive or negative with probability 1/2, so the more dimensions, the less likely that all agree. In one dimension critical points are essentially all minima
or maxima, which is why sketches on paper mislead (Lecture 5, slide 58, ≈59:30–1:01:47).

**2. The minima that exist are good.** For random Gaussian landscapes, Bray and Dean (2006) find that a critical point's error $\epsilon$, its loss above the global minimum, rises together with its index $\alpha$. High error means many negative eigenvalues, hence a saddle. Index zero means low error (Lecture 5, slides 56–57, ≈57:59–59:30).
Some non-convex problems provably have no bad minima at all, such as matrix completion and a one-layer MLP. Others do have them (Lecture 5, slide 60, ≈1:04:10–1:04:55).

**3. Gradient descent does not stay at saddles.** The set of starting points that lead to a saddle is vanishingly small, and Lee et al. (2016, 2017) prove convergence to a *local* minimum when all saddles are strict (Lecture 5, slide 62, ≈1:05:40–1:06:28; the slide prints "global", which Kotha corrects). Adding a little noise also helps to
escape (Lecture 5, slide 61). None of this says how *long* it takes.

Together: gradient descent ends in a minimum, and the minima are good. "Chill out when doing gradient descent" (Lecture 5, slide 64).

## Evidence from networks

Dauphin et al. (2014) measured critical points of networks on MNIST and CIFAR-10. Error rises with index on both, as predicted (Lecture 5, slide 59, ≈1:03:25).

![Lecture 5, slide 59 — Statistical physics intuition](../raw/images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-59.jpg)

*Lecture 5, slide 59 — panels (a) and (c): training error against the fraction of negative eigenvalues, one dot per critical point. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_05.pdf)*

## Saddles still shape training

In deep *linear* networks, training provably passes near a sequence of saddles. The loss sits on a plateau near each and drops when it leaves (Lecture 5, slide 63, ≈1:06:28–1:07:15).

![Lecture 5, slide 63 — Saddle-to-Saddle](../raw/images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-63.jpg)

*Lecture 5, slide 63 — middle panel: a loss curve made of plateaus and drops, one plateau for each saddle visited. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_05.pdf)*

A familiar special case is initialization. With all-zero weights every gradient is zero, which is a saddle, and random initialization is what avoids it (Lecture 2, slide 36, ≈42:46; see [training stochasticity](training-stochasticity.md#where-it-comes-from)).

## How far to trust it

- The theory concerns random functions and simplified networks. It arose partly as an explanation for the observation that practitioners never had to care (≈1:11:06).
- If training seems to level off, it is probably not stuck: training longer usually helps, and the model's size sets a limit too (≈1:08:00–1:08:45).
- Whether SGD's noise is what avoids saddles is plausible and untested here. The proposed test is to compare the index under full-batch and stochastic training (≈1:08:45–1:09:31).

## Related pages

[Flat minima and SAM](flat-minima-and-sam.md) · [The Hessian and curvature](hessian-and-curvature.md) · [Weight averaging and basins](weight-averaging-and-basins.md) · [The river valley](river-valley.md) ·
[µP and width scaling](mup-and-width-scaling.md), another argument from random matrices
