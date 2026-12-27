# The noisy quadratic model

The *noisy quadratic model* (NQM) is gradient descent on a quadratic bowl whose gradients carry random noise. It is about the simplest optimization
problem there is, and it predicts how learning rate, batch size, momentum and preconditioning interact in real networks. It comes from
Zhang et al. (2019), "Which Algorithmic Choices Matter at Which Batch Sizes?". Source:
[Lecture 3](04-noisy-quadratic-model-momentum-weight-decay.md), ≈21:52–51:16; slide numbers are PDF pages.

## Definition

Start with a quadratic loss with curvature matrix $H$, and rotate the coordinates to its axes (Lecture 3, slide 18, ≈24:55–26:30):

$$L(\theta) = \tfrac{1}{2} \theta^\top H \theta = \tfrac{1}{2} \sum_i h_i \theta_i^2$$

The eigenvalue $h_i$ is the curvature along axis $i$. The gradient is observed with Gaussian noise of covariance $C$, and averaging a batch of $B$ examples divides that
by $B$:

$$g(\theta) = H\theta + \epsilon_B, \qquad \epsilon_B \sim N(0, C/B)$$

One assumption makes it easy: **$C$ has the same axes as $H$**. Every coordinate is then a separate one-dimensional problem with curvature $h_i$ and noise $c_i$. (The
slide drops the $\tfrac{1}{2}$ from its second expression; it is restored here.)

## What SGD does

With learning rate $\alpha$ and unit Gaussian noise $\epsilon_i$, coordinate $i$ follows (Lecture 3, slide 19, ≈27:15–28:48)

$$\theta_i(t+1) = (1 - \alpha h_i) \theta_i(t) + \alpha \sqrt{c_i/B} \thinspace \epsilon_i$$

$$\mathbb{E}[\ell(\theta_i(t))] = (1 - \alpha h_i)^{2t} \thinspace \mathbb{E}[\ell(\theta_i(0))] + \left(1 - (1 - \alpha h_i)^{2t}\right) \frac{\alpha c_i}{2B(2 - \alpha h_i)}$$

The expected loss is a **decaying start** plus a **steady state**.

![Lecture 3, slide 19 — Dynamics under the NQM](../raw/images/04-noisy-quadratic-model-momentum-weight-decay/slide-19.jpg)

*Lecture 3, slide 19 — particles hover around the minimum; the steep direction settles fast at a high loss, the flat one slowly at a lower loss. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf)*

| To make this better | raise | but it costs |
| --- | --- | --- |
| Decay rate | the learning rate $\alpha$ | a higher steady state |
| Steady state | the batch size $B$ | more compute per step |
| Steady state | (or lower $\alpha$) | slower decay |

In the animation, the steep direction settles within a few hundred steps at a high level. The flat one takes thousands of steps to reach a lower level.

## Prediction: a critical batch size

![Lecture 3, slide 20 — Batch size vs learning rate dynamics](../raw/images/04-noisy-quadratic-model-momentum-weight-decay/slide-20.jpg)

*Lecture 3, slide 20 — left, the noise wall has moved up to the stability wall; right, steps fall in proportion to batch size and then level off. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf)*

To reach a target loss in the fewest steps, use the highest learning rate allowed. Two walls limit it (Lecture 3, slide 20, ≈28:48–30:20):

- **The noise wall.** Above it, the steady state exceeds the target. It moves right in proportion to $B$, so the best learning rate grows
  **linearly with batch size** and the number of steps falls in proportion.
- **The stability wall**, at $\alpha = 2/h$ for the largest curvature $h$. Above it, descent diverges even with no noise. It does not move. (A real network does not diverge there; it [hovers at that threshold](edge-of-stability.md).)

When the noise wall reaches the stability wall, larger batches reduce noise that no longer limits anything. This is the **critical batch size**, a gradual bend and not a
hard limit (≈52:48). Adding noise on purpose cannot help, because the limit at large batches is stability (≈52:02–53:34).

![Lecture 3, slide 17 — Why NQM?](../raw/images/04-noisy-quadratic-model-momentum-weight-decay/slide-17.jpg)

*Lecture 3, slide 17 — what the model gets right: learning rate rising with batch size (left), and steps falling until a critical batch (right). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf)*

Experiments on real networks show both effects (Lecture 3, slide 17, ≈23:24–24:55). On CIFAR the best learning rate for SGD
follows the predicted line up to a batch of about $2^7$, then stops rising. With momentum it goes on rising for longer.

## Prediction: when momentum and preconditioning help

Both speed up the decay and worsen the steady state. So they **help with large batches and not with small ones**. The reasoning and the evidence are on
[momentum and preconditioning](momentum-and-preconditioning.md).

## Prediction: anneal the learning rate

The steady state depends on the learning rate, so go fast first and lower the rate at the end, when the steady state is what remains (≈53:34–54:19). This is
also why loss curves bend where the schedule does; see [debugging training](debugging-training.md#reading-loss-curves).

Lecture 5 adds a second cure, **averaging the weights** along the run (Polyak averaging). In theory it removes the steady state even at a constant learning rate, because points on opposite
sides of the bowl average to near its bottom ([Lecture 5](07-loss-landscapes-basins-river-valleys-saddle-points.md#the-river-valley), slide 41, ≈39:27–40:13). A quadratic with one steep and one flat direction is also the simplest
[river valley](river-valley.md) (Lecture 5, ≈43:17–44:03).

## How to use it

The algorithms studied are deliberately plain. A quadratic is easy to solve outright, for instance with Newton's method, but that
would teach nothing about training networks (≈39:38). Use the model as "mental math" for limits and dependencies between hyperparameters (≈51:16). It
has also been built into scaling laws that include batch size (Lecture 3, slide 30, ≈48:57).

## Limits

![Lecture 3, slide 31 — Limits of convex, quadratics](../raw/images/04-noisy-quadratic-model-momentum-weight-decay/slide-31.jpg)

*Lecture 3, slide 31 — where the quadratic picture fails: full-batch training that spikes at high learning rates and still makes fast progress. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf)*

Real networks are not quadratics. Full-batch descent at a high learning rate makes fast progress while its loss spikes irregularly. On a
quadratic without momentum, you either converge cleanly or blow up (Lecture 3, slide 31, ≈49:44–50:29). Asked how far to trust the model,
Hashimoto backs its broad batch-size predictions for language models even at large scale, and would bet "much less" on the detailed damping
diagrams (≈36:31).

## Related pages

[Momentum and preconditioning](momentum-and-preconditioning.md) · [Optimizers](optimizers.md) · [Scaling laws](scaling-laws.md) ·
[Hyperparameter tuning](hyperparameter-tuning.md) · [Training stochasticity](training-stochasticity.md) · [Edge of stability](edge-of-stability.md) · [The Hessian and curvature](hessian-and-curvature.md) ·
[µP and width scaling](mup-and-width-scaling.md), the course's other toy model of scaling
