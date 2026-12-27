# Optimizers for deep learning: SGD to AdamW and Muon

What the parts of an optimizer do, how AdamW combines them, and why deep learning's optimizers differ from those of
classical theory. Sources: [Lecture 3](04-noisy-quadratic-model-momentum-weight-decay.md), [Lecture 4](05-mup-muon-scaling-optimizers.md) for Muon, [Lecture 6](08-sharpness-edge-of-stability-flat-minima.md) for what adaptivity does, and [Lecture 1](01-intro-deep-learning-by-prediction.md)
for the course's default; slide numbers are PDF pages.

## The parts

With parameters $\theta$, learning rate $\eta$ and $\ell_t$ the loss on the batch drawn at step $t$, stochastic gradient descent (SGD) is
(Lecture 3, slide 5, ≈3:14)

$$\theta_t = \theta_{t-1} - \eta \nabla \ell_t(\theta_{t-1})$$

Each variation changes the path it takes:

| Part | What it changes | What to look for in the pictures below |
| --- | --- | --- |
| Learning rate | step length | too large diverges, too small crawls |
| Batch size | noise in the gradient | small batches jitter around the minimum |
| Preconditioner | the shape of the bowl: a separate rate per direction | the zig-zag disappears |
| Momentum | memory of past gradients | faster along steady directions, with overshoot |

![Lecture 3, slide 6 — Learning rate and Batching](../raw/images/04-noisy-quadratic-model-momentum-weight-decay/slide-6.jpg)

*Lecture 3, slide 6 — learning rate and batch size: too large a rate diverges, too small a one crawls, and batch 1 (orange) jitters. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf)*

![Lecture 3, slide 7 — Preconditioning](../raw/images/04-noisy-quadratic-model-momentum-weight-decay/slide-7.jpg)

*Lecture 3, slide 7 — preconditioning (teal) goes smoothly to the minimum where gradient descent (dashed) zig-zags. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf)*

![Lecture 3, slide 8 — Momentum](../raw/images/04-noisy-quadratic-model-momentum-weight-decay/slide-8.jpg)

*Lecture 3, slide 8 — momentum (purple) swings wide and overshoots the minimum before returning. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf)*

Gradient descent can also be read as a choice of geometry: follow the linear approximation of the loss, but stay near the current point, with "near" measured by
Euclidean distance. Changing that distance gives other optimizers (Lecture 4, slide 37, ≈50:16), and that is the route to Muon below.

How the last two depend on batch size is on [momentum and preconditioning](momentum-and-preconditioning.md).

## AdamW

AdamW keeps running averages of the gradient $g_t$ and of its square (Lecture 3, slide 10, ≈11:04–12:37):

$$m_{t+1} = \beta_1 m_t + (1-\beta_1) g_t, \qquad v_{t+1} = \beta_2 v_t + (1-\beta_2) g_t^2$$

$$\widehat{m}_ {t+1} = \frac{m_{t+1}}{1-\beta_1^{t+1}}, \qquad \widehat{v}_ {t+1} = \frac{v_{t+1}}{1-\beta_2^{t+1}}, \qquad
W_{t+1} = W_t - \eta_t \frac{\widehat{m}_ {t+1}}{\sqrt{\widehat{v}_ {t+1}} + \epsilon} - \eta_t \lambda W_t$$

Here $W_t$ are the weights, $\beta_1$ and $\beta_2$ the decay rates of the averages, $\lambda$ the weight decay and $\epsilon$ a small constant. (Two slips on
slide 10 are corrected here: it omits the square root, as Hashimoto points out (≈11:51), and it prints $\beta_1$ where the correction of $v$ needs
$\beta_2$.)

- **$m$ is the momentum and $v$ is the preconditioner.** Dividing by $\sqrt{v}$ gives each parameter its own step size.
- **It behaves somewhat like sign descent.** With a constant gradient the fraction becomes $\pm 1$, whatever the gradient's size (≈11:51–12:37).
- **The W is for decoupled weight decay.** Decay acts on the weights directly, without passing through $m$ and $v$ (≈12:37).

**What the division by $\sqrt{v}$ achieves.** Lecture 6 studies RMSProp, which is Adam without momentum. It holds the step near the largest stable size for the current curvature, without measuring the curvature, and its oscillations push the run toward flatter regions, where larger steps are possible (Lecture 6,
slides 43–45). See [adaptive step sizes](adaptive-step-sizes.md).

The course's default uses $\beta_1 = 0.9$, $\beta_2 = 0.95$ and weight decay 0.1; see [the d8 model organism](d8-model-organism.md).

## Muon

AdamW treats a weight matrix as a list of separate numbers. [Muon](muon.md) treats it as a matrix: it takes the momentum, sets all its singular values to roughly the same size with a few
matrix multiplications, and steps in that direction, leaving parameters that are not matrices to AdamW (Lecture 4, slide 40, ≈54:10–54:55). In Moonshot AI's study it reached the same loss as AdamW with 0.519 times the
FLOPs (Lecture 4, slide 43, ≈59:37). Learning rates may also need to differ between layers as a model gets wider; see [µP and width scaling](mup-and-width-scaling.md).

## Second-order methods

SGD, AdamW and Muon use gradients only. Newton's method also uses curvature, by multiplying the gradient by the inverse Hessian. Its safer relative, Gauss–Newton, reached a target loss in about 50 steps where AdamW needed over 3,000, but each step costs far
more, which is why first-order methods are used in practice ([Lecture 5](07-loss-landscapes-basins-river-valleys-saddle-points.md#second-order-optimizers), slides 33–37, ≈28:33–33:58). See [the Hessian and curvature](hessian-and-curvature.md).

## Sharpness-aware minimization

SAM looks for weights whose whole neighbourhood has a low loss, by taking the gradient at a nearby bad point. It costs extra compute and helps most when labels are noisy (Lecture 6, slides 64–66). See [flat minima and SAM](flat-minima-and-sam.md).

## Why not use the optimal algorithms of convex theory?

**Different goal.** Theory measures how quickly the optimization error goes to zero. Learning needs a decent solution fast, because the finite sample
already blurs which model is best (Lecture 3, slide 11, ≈14:09–14:57).

**Different scope.** These optimizers need to work on neural networks only. Adam makes the point: for any fixed $\beta$ values there are convex
functions on which it cycles forever, and it does not matter in practice, because language models are never trained to convergence
(Lecture 3, slide 12, ≈16:30–18:01).

![Lecture 3, slide 12 — Does adam converge?](../raw/images/04-noisy-quadratic-model-momentum-weight-decay/slide-12.jpg)

*Lecture 3, slide 12 — a convex function on which SGD and Nesterov settle while Adam keeps moving. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf)*

**The network can move too.** Residual connections and layer norm were adopted because they make losses easy to optimize, and optimizers then exploit the
structure they create (Lecture 3, slide 13, ≈18:01–18:47). [Hyperball](hyperball.md) is the lecture's strongest example.

![Lecture 3, slide 13 — Implications for optimizer architecture codesign](../raw/images/04-noisy-quadratic-model-momentum-weight-decay/slide-13.jpg)

*Lecture 3, slide 13 — co-design: architectures that make losses easy to optimize (top), and optimizers that exploit the structure (bottom). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf)*

This does not make theory useless. It is "sometimes useful", and the skill is knowing which piece applies (≈19:32). The
[noisy quadratic model](noisy-quadratic-model.md) is the piece that has proved its worth.

## Comparing optimizers

Claims that a new optimizer beats AdamW have often come down to an under-tuned AdamW (Lecture 2, slide 12, ≈12:30–13:17); see
[hyperparameter tuning](hyperparameter-tuning.md). Batch size matters as well, since optimizers that tie at small batches can separate at large ones
(Lecture 3, slide 26, ≈41:58).

## Related pages

[Noisy quadratic model](noisy-quadratic-model.md) · [Momentum and preconditioning](momentum-and-preconditioning.md) ·
[Weight decay and the effective learning rate](weight-decay-and-effective-learning-rate.md) · [Hyperball](hyperball.md) · [Muon](muon.md) · [µP and width scaling](mup-and-width-scaling.md) · [Adaptive step sizes](adaptive-step-sizes.md) · [Edge of stability](edge-of-stability.md) · [The Hessian and curvature](hessian-and-curvature.md)
