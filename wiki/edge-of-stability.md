# The edge of stability

Why does a network's sharpness rise during training and then stop at a value set by the learning rate? This page explains the effect, the mechanism that causes it, and the *central flow*, an equation that predicts the smoothed course of training. Source:
[Lecture 6](08-sharpness-edge-of-stability-flat-minima.md), which follows the tutorial at <https://centralflows.github.io>; slide numbers are PDF pages. The [Quiz 3 review](09-optimization-loss-landscapes-quiz.md) adds measurements on the course's model, always labelled "Quiz 3 review"; other slides and times are Lecture 6's.

## The effect

*Sharpness*, $S$, is the largest eigenvalue of the [Hessian](hessian-and-curvature.md). On a quadratic loss, gradient descent with learning rate $\eta$ is stable only while $S \lt 2/\eta$. Beyond that it oscillates with growing swings and diverges (Lecture 6, slides 4–5, ≈2:23–3:08).

A network trained with full-batch gradient descent behaves differently (Lecture 6, slides 7–12, ≈3:54–7:03):

1. **Progressive sharpening.** Sharpness rises steadily until it passes $2/\eta$.
2. **Oscillation.** The weights swing along the top eigenvector, wider each step, and the loss spikes.
3. **Self-stabilization.** Sharpness drops back below the threshold and the swings die out.
4. **Repeat.** For the rest of training sharpness hovers around $2/\eta$ while the loss falls unevenly.

![Lecture 6, slide 10 — Sharpness in deep networks](../raw/images/08-sharpness-edge-of-stability-flat-minima/slide-10.jpg)

*Lecture 6, slide 10 — loss falls with spikes (left) while sharpness climbs to 2/η = 100 and stays there (right). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_06.pdf)*

The level follows the learning rate: 0.02 gives about 100 and 0.01 gives about 200 (Lecture 6, slide 11, ≈6:16–7:03). So **a higher learning rate means a flatter region**, and lowering the rate lets the landscape get sharper (≈27:13–28:01). Several eigenvalues can sit at the threshold at once (Lecture 6, slide 16).

## Why sharpness comes back down

Displace the weights by $x$ along the top eigenvector $u$ and expand the gradient (Lecture 6, slides 14–15, ≈8:37–10:10):

$$\nabla L(\overline{w} + xu) = \nabla L(\overline{w}) + x \thinspace S(\overline{w}) \thinspace u + \frac{1}{2} x^2 \thinspace \nabla S(\overline{w}) + \mathcal{O}(x^3)$$

The second term causes the oscillation. The third is the gradient of the sharpness, so descending along it *reduces* sharpness, and by more when the swings are wider. A quadratic has constant curvature and no such term, which is why it diverges instead.

What causes the *rise* is unknown. Progressive sharpening is described as "an invisible force" that is always present, and the edge of stability only holds it back (≈28:47–29:33, ≈56:13–56:58).

## The central flow

*Gradient flow*, $dw/dt = -\eta \nabla L(w)$, is the usual continuous model of training. It is accurate until sharpness reaches the threshold and wrong after it (Lecture 6, slide 18). The central flow adds the averaged effect of the oscillation (Lecture 6, slides 19–22, ≈12:28–17:56):

$$\frac{dw}{dt} = -\eta \left[ \nabla L(w) + \frac{1}{2} \sigma^2(t) \nabla S(w) \right], \qquad
\sigma^2(t) = \frac{2 \langle -\nabla L(w), \nabla S(w) \rangle}{\Vert \nabla S(w) \Vert^2}$$

Here $\sigma^2(t)$ is the strength of the oscillation. Its formula comes from requiring that sharpness stay constant at the edge. The flow then predicts the averaged loss, the outputs on single examples and the weights themselves.

![Lecture 6, slide 23 — Central Flow](../raw/images/08-sharpness-edge-of-stability-flat-minima/slide-23.jpg)

*Lecture 6, slide 23 — the central flow (black dashed) follows the average of gradient descent (blue); gradient flow (red dashed) does not. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_06.pdf)*

It is the path along the bottom of the [river valley](river-valley.md), and it can also predict the higher loss you measure up on the walls (Lecture 6, slide 26, ≈23:17–24:49).

## Where the threshold sits for other optimizers

The rule stays the same, $S \approx 2$ divided by the *effective* learning rate. What changes is that rate.

| Setting | Effective learning rate | Sharpness settles near | Source |
| --- | --- | --- | --- |
| Full batch | $\eta$ | $2/\eta$ | Lecture 6, slide 10 |
| Full batch, momentum $\beta$ | $\eta/(1+\beta)$ | $2(1+\beta)/\eta$, higher | Lecture 6, slide 31 |
| Small batch, momentum $\beta$ | about $\eta/(1-\beta)$ | about $2(1-\beta)/\eta$, lower | Lecture 6, slide 32 |
| Scalar RMSProp | $\eta/\sqrt{\nu}$ | $2\sqrt{\nu}/\eta$, which moves; $\eta S/\sqrt{\nu}$ stays near 2 | Lecture 6, slides 35–36 |

![Lecture 6, slide 33 — Interaction with momentum](../raw/images/08-sharpness-edge-of-stability-flat-minima/slide-33.jpg)

*Lecture 6, slide 33 — measured on a small network: momentum raises the level with full batches (left) and lowers it at batch size 8 (right). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_06.pdf)*

With full batches successive gradients point in opposite directions, so momentum cancels them. With small batches they are nearly independent, so momentum adds them up (≈31:07–35:02). Adaptive optimizers have [their own page](adaptive-step-sizes.md).

## Limits

The picture is less clean for cross-entropy loss, minibatches, full optimizers such as AdamW, and very high learning rates (Lecture 6, slide 56, ≈55:28–56:13). Assignment 3 has students measure it on the course's model with full-batch gradient descent on a few sequences, and the [Quiz 3 review](09-optimization-loss-landscapes-quiz.md) shows what they find
(questions 5 and 6). Sharpness passes $2/\eta$ and overshoots it, by more at a larger step: with 256 sequences at $\eta$ = 0.2, $\eta\lambda_{\max}$ has a median of about 4.7, not 2, and the run does not diverge. Once the few
sequences are memorized, sharpness falls off the edge, later with more data (Quiz 3 review, slides 26 and 28). Deeper networks reach the edge sooner: depth 16 at update 225, depth 8 at 375, depth 4 at 575 (Quiz 3 review,
slide 30), as the original paper also reports. And weight decay moves sharpness at nearly fixed loss; see [flat minima and SAM](flat-minima-and-sam.md#the-evidence).

The learning rate's hold on sharpness also shows in full AdamW training. After 32 epochs on DNA with a peak rate of 0.003, the Adam-preconditioned sharpness is 15,467 at a constant rate and 100,962 after a linear decay to zero ([Quiz 6 review](17-dropout-learning-rate-schedules-ema-quiz.md), slide 40).

## Related pages

[Adaptive step sizes and RMSProp](adaptive-step-sizes.md) · [Flat minima and SAM](flat-minima-and-sam.md) · [The Hessian and curvature](hessian-and-curvature.md) · [The river valley](river-valley.md) ·
[Noisy quadratic model](noisy-quadratic-model.md) · [Momentum and preconditioning](momentum-and-preconditioning.md)
