# Bias, variance and double descent

How classical statistics thinks about generalization, and why deep learning seemed to break the rule. Source:
[Lecture 10](15-regularization-fine-tuning-limited-data.md), slides 15–25, ≈8:41–21:43; slide N is PDF page N. The analysis is of linear
regression, the statistician's toy model; the lecture uses it for intuition, not as a model of neural networks.

## The setting

There are $n$ data points and $p$ parameters, with inputs $x^{(i)} \sim N(0, I_p)$, noise $\varepsilon^{(i)} \sim N(0, \sigma^2)$ and labels
$y^{(i)} = w^T x^{(i)} + \varepsilon^{(i)}$ for an unknown $w$ in $\mathbb{R}^p$ (slide 15). Stacking the inputs as the rows of $X$ and the
labels as $y$:

- With $p \lt n$, least squares has one solution, *ordinary least squares*, $w^\ast = (X^T X)^{-1} X^T y$ (slide 15, ≈10:13).
- With $p \gt n$, infinitely many weights fit the training set exactly, and something must choose among them (slide 16, ≈10:59).

The natural choice is the simplest, here the smallest norm. Gradient descent from zero makes that choice by itself: its iterates stay in
the row space of $X$, so it converges to the minimum-norm interpolator (slide 17, ≈11:45–12:31),

$$\hat{\beta} = \arg\min \left\lbrace \Vert b \Vert_2 : b \text{ minimizes } \Vert y - Xb \Vert_2^2 \right\rbrace = (X^T X)^{+} X^T y$$

This is **implicit regularization**, or inductive bias: the algorithm prefers some solutions over others that fit equally well.

To change $p$ without changing the problem, the lecture uses a **latent space model**: a latent $z^{(i)} \sim N(0, I_d)$ of fixed dimension
generates both the input $x^{(i)}$ in $\mathbb{R}^p$ (through a matrix $W$) and the label $y^{(i)}$ (through $\theta$), each with Gaussian
noise (slide 18, ≈13:17).

## Bias and variance

With $p$ below $n$, test loss against $p/n$ is a U (slide 19, ≈14:02–15:33). Too few parameters cannot represent the target: high
**bias**. As $p$ approaches $n$ the model can fit anything, including the noise, and at $p = n$ the loss can be shown to be infinite: high
**variance**, the gap between test and training loss. Error splits as bias squared plus variance (slide 20). The classical cure is to
choose the complexity in the middle, measured by PAC learning, VC dimension or Rademacher complexity (slide 21, ≈16:19).

![Lecture 10, slide 20 — Perspective from statistics - Bias Variance](../raw/images/15-regularization-fine-tuning-limited-data/slide-20.jpg)

*Lecture 10, slide 20 — the measured U (left) and the textbook decomposition (right): bias² falls and variance rises as the model grows. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_10.pdf)*

## Double descent

Past $p = n$ the loss falls again, and keeps falling: about 7 at the classical minimum, off the chart at $p/n = 1$, about 2 at
$p/n = 10$ (slide 22, ≈16:19–17:06). Beyond the threshold many solutions fit, and the minimum-norm one generalizes better than the single
one forced at the threshold. This *double descent* was the 2018–2020 explanation of why deep networks keep improving as they grow
(≈17:06–17:53).

![Lecture 10, slide 22 — Perspective from statistics - Double Descent](../raw/images/15-regularization-fine-tuning-limited-data/slide-22.jpg)

*Lecture 10, slide 22 — the second descent: past p/n = 1 (dashed) the loss comes down below the classical minimum. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_10.pdf)*

## Explicit regularization removes the bump

With a prior that the weights are small, $w \sim N(0, \tau^2 I_p)$, the optimal estimate is **ridge regression** (slide 23, ≈18:38):

$$w^\ast = (X^T X + (\sigma^2/\tau^2) I_p)^{-1} X^T y$$

A small $\tau^2$ means strong shrinkage; $\tau^2 \to \infty$ is a flat prior and no penalty (≈19:24). Ridge has a unique solution at every
$p$, so nothing is left to implicit choice (≈19:24–20:10). With its strength $\lambda$ tuned, the peak disappears and the loss falls
monotonically in $p$; too strong a penalty ($\lambda = 100$) is worse everywhere (slide 24, ≈20:10).

![Lecture 10, slide 24 — Perspective from statistics - Explicit Regularization](../raw/images/15-regularization-fine-tuning-limited-data/slide-24.jpg)

*Lecture 10, slide 24 — tuned ridge (λ from 0.1 to 10) falls smoothly through p/n = 1, where the unregularized curve spikes. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_10.pdf)*

## The two lessons for deep learning

For real data the right complexity measure is unknown (slide 25, ≈20:56–21:43). [Lecture 11](16-compression-description-length-generalization.md) proposes one, the [description length](minimum-description-length.md) of the function. Still:

1. Training may have an inductive bias that minimizes the right kind of complexity and improves generalization.
2. Look for explicit regularizers that improve both the loss and the cleanness of scaling.

Lecture 10 then finds the deep-learning analogue of ridge in large weight decay, which turns a stalled parameter-scaling curve into a
power law; see [pre-training with limited data](data-constrained-pretraining.md).

## Related pages

[Lecture 11](16-compression-description-length-generalization.md) · [Lecture 10](15-regularization-fine-tuning-limited-data.md) · [Pre-training with limited data](data-constrained-pretraining.md) ·
[Realized expressivity](realized-expressivity.md), on the simplicity bias of trained networks · [Flat minima and SAM](flat-minima-and-sam.md)
