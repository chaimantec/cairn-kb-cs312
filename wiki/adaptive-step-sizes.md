# Adaptive step sizes: what RMSProp and Adam are doing

Adam divides each step by a running average of gradient sizes. This page explains what that achieves, using the [edge of stability](edge-of-stability.md). Source: [Lecture 6](08-sharpness-edge-of-stability-flat-minima.md), slides 34–55, ≈36:35–55:28; slide numbers are PDF pages. The [Quiz 3 review](09-optimization-loss-landscapes-quiz.md) adds one measurement on the course's model, labelled as such. The analysis is of
RMSProp, which is [Adam](optimizers.md#adamw) without momentum, trained with full batches.

## Effective step size and effective sharpness

*Scalar RMSProp* keeps one number $\nu$ for the whole network, a running average of the squared gradient norm with decay $\beta_2$, and steps by $\eta/\sqrt{\nu}$ times the gradient (Lecture 6, slide 34, ≈36:35). That is its **effective step size**. Oscillation then sets in when the **effective sharpness**
$\eta S/\sqrt{\nu}$ passes 2, with $S$ the largest eigenvalue of the Hessian. In experiments the effective sharpness does settle at 2, while $S$ itself keeps growing (Lecture 6, slides 35–36, ≈37:21–38:56).

![Lecture 6, slide 36 — Scalar RMSProp](../raw/images/08-sharpness-edge-of-stability-flat-minima/slide-36.jpg)

*Lecture 6, slide 36 — the sharpness (bottom left) grows throughout; the effective sharpness (bottom right) settles around 2. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_06.pdf)*

Two forces hold it there (Lecture 6, slide 37, ≈38:56–39:43): oscillation lowers $S$, as in plain gradient descent, and it also raises gradient norms, so $\nu$ grows and the steps shrink. A higher $\beta_2$ slows the second force, leaving more to the first. Over a long run that gives lower sharpness and lower
$\nu$ (Lecture 6, slides 38–39, ≈40:35–42:10).

## Two benefits

1. **The step adapts.** Holding the effective sharpness at 2 means stepping by $2/S$, the largest stable step at each point, without ever measuring $S$ (Lecture 6, slide 43, ≈44:29–45:15).
2. **The landscape gets flatter.** Oscillation also pushes $S$ down, which makes $2/S$ larger. In a simulated flow without this effect, sharpness after 1,000 steps is about twice as high, steps are about half as long and the loss is about 0.157 instead of 0.104 (Lecture 6, slide 45, ≈46:50–47:35).

![Lecture 6, slide 45 — Scalar RMSProp](../raw/images/08-sharpness-edge-of-stability-flat-minima/slide-45.jpg)

*Lecture 6, slide 45 — removing the sharpness-lowering term (red dashed) gives higher sharpness, smaller steps and slower progress. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_06.pdf)*

**What the learning rate does, then.** At the edge of stability the step is $2/S$ for any $\eta$. A larger $\eta$ speeds up training indirectly: stronger regularization of sharpness, lower $S$, larger steps (Lecture 6, slide 46, ≈48:21–49:07).

## One step size per parameter

Full RMSProp has a separate $\nu$ for each parameter, which is diagonal [preconditioning](momentum-and-preconditioning.md#preconditioning) with $P = \mathrm{diag}(\sqrt{\nu}/\eta)$. Its edge of stability appears in the *effective Hessian* $P^{-1}H$, whose top eigenvalues settle at 2 (Lecture 6, slides 47–49, ≈49:07–50:39).

Once $\nu$ has settled, $P$ solves this problem (Lecture 6, slide 51, ≈51:30–52:17):

$$\min_{P \text{ diagonal}, \thinspace P \succeq 0} \enspace \mathrm{trace}(P) + \frac{1}{\eta^2} \Vert \nabla L(w) \Vert^2_{P^{-1}} \quad \text{such that} \quad H(w) \preceq 2P$$

- The constraint keeps every direction stable.
- $\mathrm{trace}(P)$ is the sum of inverse step sizes, so the first term asks for the largest stable steps. Without the diagonal restriction its solution is $\frac{1}{2}H(w)$, preconditioning with the [Hessian](hessian-and-curvature.md) (Lecture 6, slide 53, ≈53:54).
- The second term is the speed of optimization, and RMSProp makes it *small*. It slows training (Lecture 6, slide 54, ≈53:54–54:40).

![Lecture 6, slide 54 — RMSProp](../raw/images/08-sharpness-edge-of-stability-flat-minima/slide-54.jpg)

*Lecture 6, slide 54 — optimization speed on a log scale: the first term alone (orange) is faster than RMSProp's own preconditioner (blue) almost throughout. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_06.pdf)*

So RMSProp is as close to a second-order method as a diagonal matrix can get, plus a term that holds it back. Kotha suggests this could inspire a better algorithm (≈54:40).

## Normalization amplifies whatever it is fed

The [Quiz 3 review](09-optimization-loss-landscapes-quiz.md#q7-training-in-the-top-subspace) shows the other side of dividing by gradient size. On the course's model, feeding AdamW only the component of each gradient in the top-10
eigenspace of the Hessian, a small part of it, sent the validation loss from 3.32 to 6.86 in 300 steps. Adam "will divide it by the second-moment normalizer and make it basically unit-sized" (Quiz 3 review, slide 39, ≈21:57), so
tiny, unhelpful gradients become full-size steps.

## Limits

The derivation covers neither momentum nor minibatches together with adaptivity, so it does not yet describe Adam as used in practice (Lecture 6, slides 29 and 56, ≈30:21, ≈55:28).

## Related pages

[Edge of stability](edge-of-stability.md) · [Optimizers](optimizers.md) · [Momentum and preconditioning](momentum-and-preconditioning.md) · [The Hessian and curvature](hessian-and-curvature.md) · [Muon](muon.md)
