# Momentum and preconditioning: why they need large batches

Momentum and preconditioning are the two additions that turn SGD into Adam. The surprising result here is that at very small batch sizes they gain
you little. This page explains why, using the [noisy quadratic model](noisy-quadratic-model.md), and gives the evidence. Source:
[Lecture 3](04-noisy-quadratic-model-momentum-weight-decay.md), ≈30:20–48:57, and [Lecture 6](08-sharpness-edge-of-stability-flat-minima.md) where named; slide numbers are PDF pages.

## Momentum and the effective learning rate

For a coordinate with curvature $h_i$ and gradient noise $c_i$, at batch size $B$, momentum SGD keeps a decaying sum $m_i$ (Lecture 3, slide 21, ≈30:20–31:07):

$$m_i(t+1) = \beta m_i(t) + h_i \theta_i(t) + \sqrt{c_i/B} \thinspace \epsilon_i, \qquad \theta_i(t+1) = \theta_i(t) - \alpha m_i(t+1)$$

Under a steady gradient the sum builds up to $1/(1-\beta)$ times one gradient, so momentum moves like SGD with an **effective learning rate** of $\alpha/(1-\beta)$.
With $\beta = 0.9$ that is ten times $\alpha$. How good the match is depends on the damping.

![Lecture 3, slide 22 — Understanding momentum dynamics in NQM](../raw/images/04-noisy-quadratic-model-momentum-weight-decay/slide-22.jpg)

*Lecture 3, slide 22 — overdamped and underdamped paths, and distance to the minimum over time in a steep and a flat direction. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf)*

- **Overdamped** (small $\beta$): the path slides into the minimum. At small $\beta$ it nearly coincides with SGD at the effective rate; nearer the boundary it is faster.
- **Underdamped** (large $\beta$): the path overshoots and oscillates, and convergence gets *slower* as $\beta$ rises further.
- **At the boundary** convergence is fastest.

![Lecture 3, slide 23 — Damping, momentum, and convergence rates](../raw/images/04-noisy-quadratic-model-momentum-weight-decay/slide-23.jpg)

*Lecture 3, slide 23 — momentum (orange) is fastest at the damping transition; SGD at the matching rate (blue) overtakes it soon after, then collapses as it nears its limit, 2/h. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf)*

On this single coordinate, SGD at the effective rate overtakes momentum soon after momentum becomes underdamped: the transition is at $\beta \approx 0.74$ and the two rates cross at about 0.80 (read off the animation; Lecture 3, slide 23, ≈34:12–35:45). So what is momentum for? SGD has a
ceiling: it diverges when its rate passes $2/h$. Momentum's *effective* rate can pass that value without diverging. Where SGD is
pinned against its ceiling, momentum wins (≈35:45–38:04).

**With many coordinates**, one $\beta$ has to serve all of them. If all were underdamped, lowering $\beta$ would help every one, so the best choice leaves at least one
overdamped (Lecture 3, slide 24, ≈38:04–38:50). The flat, overdamped coordinate is the slowest and sets the pace, and along it
momentum equals SGD at the effective rate, as long as that rate is stable (≈39:38).

![Lecture 3, slide 24 — Overdamped dynamics control the convergence](../raw/images/04-noisy-quadratic-model-momentum-weight-decay/slide-24.jpg)

*Lecture 3, slide 24 — momentum and matched SGD: different in the steep direction, almost identical in the flat one, which decides the pace. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf)*

## Preconditioning

A preconditioner multiplies the gradient by $P^{-1}$ to even out the curvatures. The model studies $P = H^p$, where $H$ is the curvature matrix, $p = 0$ is plain
SGD and $p = 1$ is ideal (Lecture 3, slide 28, ≈45:48–47:23):

$$\mathbb{E}[\mathcal{L}(\theta(t))] \le \sum_i \left(1 - \alpha h_i^{1-p}\right)^{2t} \mathbb{E}[\ell(\theta_i(0))] + \sum_i \frac{\alpha c_i h_i^{-p}}{2B(2 - \alpha h_i^{1-p})}$$

A larger $p$ shrinks the first sum, so convergence is faster. It raises the second, because stretching a direction stretches its noise too. At $p = 1$ this is Newton's method, whose cost and practical substitutes are on
[the Hessian and curvature](hessian-and-curvature.md) (Lecture 5, slides 33–37).

## The shared conclusion

Both tools trade a higher noise floor for faster convergence (Lecture 3, slide 25, ≈40:26–41:11, ≈47:23–48:09).

| | Small batch | Large batch |
| --- | --- | --- |
| Noise floor | high, and it limits you | low, with room to spare |
| Learning rate | forced to be small | pinned at the stability limit |
| Momentum | no gain, sometimes harmful | reaches effective rates SGD cannot |
| Preconditioning | cannot be turned up | speeds up convergence |

A less formal way to say it: when gradients are mostly noise, no clever processing gets much out of them (≈42:45).

## Evidence

![Lecture 3, slide 26 — Empirical support for the large-batch-momentum view](../raw/images/04-noisy-quadratic-model-momentum-weight-decay/slide-26.jpg)

*Lecture 3, slide 26 — steps to target against batch size: SGD, momentum and Adam nearly agree at small batches and fan out at large ones; K-FAC (red) is ahead throughout on CIFAR-10. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf)*

**Zhang et al.** counted the steps needed to reach a target loss at each batch size. On a transformer language model, SGD and heavy ball need the same number of steps at batches of
$2^4$ and $2^5$. By $2^{13}$, SGD needs about $2^{17.1}$ and heavy ball about $2^{15}$ (read off the chart). On CIFAR-10, SGD, heavy ball and both Adam variants start together and
fan out as the batch grows (Lecture 3, slides 26 and 29, ≈41:11–42:45, ≈48:09). K-FAC, a stronger preconditioner, is ahead throughout the CIFAR-10 chart; Hashimoto sets it aside there.

![Lecture 3, slide 27 — Other papers on momentum and batch size](../raw/images/04-noisy-quadratic-model-momentum-weight-decay/slide-27.jpg)

*Lecture 3, slide 27 — at batch size 1 even SGD is competitive (left), and it matches AdamW's GPT-3 settings on a 1.3B model (right). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf)*

**Marek et al.** trained language models at batch size 1. SGD without momentum matched the AdamW settings of the original GPT-3 paper on a 1.3B model,
which Hashimoto finds "a little bit crazy" (Lecture 3, slide 27, ≈43:32–44:17). Two qualifications from the slide: properly tuned Adam at batch size
1 did better than both, and SGD's loss climbs steeply as soon as the batch grows, from 3.80 at batch 1 to about 5.06 at batch 64.

**On the course's own model.** Assignment 2's momentum sweep at 614.4M tokens shows the same split (Quiz 2 review, slide 21). At batch 8
the loss barely moves with $\beta_1$: 2.9725 with no momentum, 2.9316 at its best, $\beta_1 = 0.98$. At batch 256 it falls from 3.2327
with no momentum to 2.9701 at 0.9 and climbs steeply after, to 3.1257 at 0.99. In the quiz's own runs, removing momentum cost 0.028 at
batch 8 and 0.25 at batch 256 (Quiz 2 review, slide 24), "a truly catastrophic number" (Quiz 2 review, ≈10:56). See the
[Quiz 2 review](06-optimization-hyperparameter-invariants-quiz.md#q4-batch-size-and-momentum).

## On real networks: the edge of stability

Lecture 6 finds the same split in where [sharpness](edge-of-stability.md), the largest curvature, settles. With full batches, successive gradients point in opposite directions, so momentum $\beta$ partly cancels them and the stable level *rises* by a factor of $1+\beta$. With small batches they are nearly independent, so momentum
adds them up and the level *falls*, by about $1-\beta$ (Lecture 6, slides 31–32, Lecture 6 ≈31:07–35:02). On a small network at a learning rate of 0.004 it went from about 500 to 976 at $\beta = 0.95$ with full batches, and from about 533 to 46 at $\beta = 0.9$ with batch size 8 (Lecture 6, slide 33).

For preconditioning, Lecture 6 works out which diagonal matrix RMSProp settles on: [adaptive step sizes](adaptive-step-sizes.md#one-step-size-per-parameter).

## What this means in practice

- Sophisticated optimizers mainly **push the usable batch size higher**. That matters because large batches can be spread over many machines (≈43:32).
- Batch size 1 generalizes well, so it suits limited data, but it uses hardware very badly (≈45:02).
- When comparing optimizers, state the batch size. The ranking depends on it.

## Related pages

[Noisy quadratic model](noisy-quadratic-model.md) · [Edge of stability](edge-of-stability.md) · [Adaptive step sizes](adaptive-step-sizes.md) · [Optimizers](optimizers.md) · [Hyperparameter tuning](hyperparameter-tuning.md) ·
[The Hessian and curvature](hessian-and-curvature.md) · [Muon](muon.md), a preconditioner that acts on whole matrices
