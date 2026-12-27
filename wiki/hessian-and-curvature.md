# The Hessian and curvature

The gradient tells you which way is down. The *Hessian*, the matrix of second derivatives, tells you how the slope itself changes, and so how large a step is safe. Source:
[Lecture 5](07-loss-landscapes-basins-river-valleys-saddle-points.md), ≈26:14–38:41, [Lecture 6](08-sharpness-edge-of-stability-flat-minima.md) and the [Quiz 3 review](09-optimization-loss-landscapes-quiz.md) where named; slide numbers are PDF pages, and times without a source are from Lecture 5.

## Definition and how to read it

For a loss $L$ with $p$ parameters, $H$ is a $p \times p$ matrix with entries $\partial^2 L / \partial\theta_i \partial\theta_j$ (Lecture 5, slide 31, ≈26:14). It gives the local quadratic approximation of the loss. Along each eigenvector, the eigenvalue describes the shape
(Lecture 5, slide 32, ≈26:14–28:33):

- **Size:** large means sharp, near zero means flat. The largest one is called the *sharpness*, and it is the subject of [Lecture 6](08-sharpness-edge-of-stability-flat-minima.md).
- **Sign:** positive curves upward, negative curves downward.

![Lecture 5, slide 32 — Hessian](../raw/images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-32.jpg)

*Lecture 5, slide 32 — all positive is a bowl, all negative a dome, mixed signs a saddle, and a zero eigenvalue a flat direction. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_05.pdf)*

At a point with zero gradient, the signs say what kind of point it is: all positive is a minimum, mixed is a saddle. (Slide 38 and the talk at ≈37:54 say "all negative" for a local minimum. That is a slip; slide 54 has it right.) See [critical points](critical-points.md).

## Using it: Newton's method and preconditioning

Newton's method divides the step in each direction by its curvature, $\theta_{t+1} = \theta_t - H^{-1}\nabla_\theta L(\theta)$ (Lecture 5, slide 33, ≈28:33). In the [noisy quadratic model](noisy-quadratic-model.md) this is preconditioning at full strength,
$p = 1$: every direction converges at the same speed, and the noise floor may rise (Lecture 5, slide 34, ≈29:18–30:05; see [momentum and preconditioning](momentum-and-preconditioning.md#preconditioning)).

There are two obstacles. The matrix has as many entries as the *square* of the parameter count. And where an eigenvalue is negative, the quadratic approximation falls forever, so following it makes no sense (≈30:53).

## The Gauss–Newton matrix

The Hessian splits exactly into two terms. The first, the Gauss–Newton matrix, keeps the curvature of the loss with respect to the model's pre-softmax outputs $z$ (Lecture 5, slide 35, ≈30:53):

$$G = \nabla_\theta f(\theta)^\top \thinspace \nabla^2_z \mathcal{L}(\theta) \thinspace \nabla_\theta f(\theta)$$

Here $f(\theta)$ is the model output ($G$ is our symbol; the slide does not name it). The dropped second term contains the curvature of the network. $G$ has no negative eigenvalues and, according to the slide, agrees with the Hessian at the minima.

**Its potential.** With the full method, Abreu et al. (2025) reached a loss of 3.25 in about 50 steps, against about 300 for SOAP, 900 for Muon and over 3,000 for AdamW. A layer-by-layer version needed about 80 (Lecture 5, slide 37, ≈33:13). The numbers count steps, and each
Gauss–Newton step costs far more than an AdamW step. Kotha also doubts some of the plot, in particular SOAP's tenfold lead over AdamW (≈37:06).

![Lecture 5, slide 37 — Second-order optimizers using the Hessian](../raw/images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-37.jpg)

*Lecture 5, slide 37 — loss against steps, both axes logarithmic: second-order methods (green, purple) need far fewer, much more expensive steps. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_05.pdf)*

Practical optimizers can be seen as cheap approximations. Adam acts as a *diagonal* preconditioner, one number per parameter (≈35:30), and layerwise Gauss–Newton keeps one block per layer (≈34:44). [Muon](muon.md) is another preconditioner, acting on whole weight matrices.

## What real spectra look like

For transformers trained with Adam at batch sizes 1, 64 and 1024 (Meterez et al. 2026; Lecture 5, slide 36, ≈31:39–33:13):

- A **dominant** group of large eigenvalues, about as many as there are words in the vocabulary, and then a long decaying **bulk**.
- Most of the Hessian's eigenvalues are positive, but many are negative.
- The Gauss–Newton matrix agrees closely with the Hessian in the dominant part and is never negative.

![Lecture 5, slide 36 — Empirical spectra](../raw/images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-36.jpg)

*Lecture 5, slide 36 — eigenvalues sorted from largest to smallest: the Hessian (red) crosses below zero at the far right, the Gauss–Newton matrix (blue) does not. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_05.pdf)*

The chart does not settle whether noisier training ends up with fewer negative eigenvalues. A student asked, and Kotha found it inconclusive (≈1:09:31).

## Why it matters for the mental models

- [River valley](river-valley.md): oscillation happens in the directions with large eigenvalues, and progress in those with small ones (Lecture 5, slide 38, ≈37:54).
- [Edge of stability](edge-of-stability.md): in training, the largest eigenvalue rises until it reaches $2/\eta$, set by the learning rate $\eta$, and hovers there (Lecture 6, slides 7–12).
- [Adaptive step sizes](adaptive-step-sizes.md): RMSProp's settled preconditioner is a diagonal solution to a problem whose unrestricted answer would be $\frac{1}{2}H$, plus a term that slows it down (Lecture 6, slides 51–54).
- [Flat minima](flat-minima-and-sam.md): the largest eigenvalue depends on how the weights are parametrized, which limits it as a predictor of generalization (Lecture 6, slide 63).
- [Critical points](critical-points.md): the share of negative eigenvalues tells saddles from minima.
- On the course's model, the top-10 eigendirections carry little useful descent: removing them from each SGD-with-momentum update costs nothing over 300 steps, and keeping only them makes no progress ([Quiz 3 review](09-optimization-loss-landscapes-quiz.md#q7-training-in-the-top-subspace), slide 38).

## Related pages

[Edge of stability](edge-of-stability.md) · [Flat minima and SAM](flat-minima-and-sam.md) · [Optimizers](optimizers.md) · [Momentum and preconditioning](momentum-and-preconditioning.md) · [Noisy quadratic model](noisy-quadratic-model.md) · [Muon](muon.md)
