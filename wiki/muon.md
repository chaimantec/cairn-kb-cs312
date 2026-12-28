# Muon

An optimizer for weight *matrices*. It takes the momentum matrix, makes all its singular values roughly equal, and steps in that direction. Source: [Lecture 4](05-mup-muon-scaling-optimizers.md),
≈48:44–1:07:28; slide numbers are PDF pages. Muon is due to Keller Jordan and others; the lecture presents his blog post and later papers.

## The algorithm

With gradient $G_t$, momentum coefficient $\mu$, momentum buffer $B_t$ (starting at 0), learning rate $\eta$ and weights $\theta_t$ (Lecture 4, slide 40, ≈54:10–54:55):

$$B_t = \mu B_{t-1} + G_t, \qquad O_t = \text{NewtonSchulz5}(B_t), \qquad \theta_t = \theta_{t-1} - \eta \thinspace O_t$$

$O_t$ approximates $U V^\top$, where $B_t = U \Sigma V^\top$ is the singular value decomposition (SVD). So Muon keeps the directions in the momentum and discards how strong each one is. Parameters that are not matrices, such as the gains in norm layers, are left to
AdamW.

## Where it comes from: choosing the geometry

Gradient descent follows the linear approximation of the loss and stays near the current point, with "near" measured by Euclidean distance (Lecture 4, slide 37, ≈50:16). Muon measures it differently. A weight update $\Delta W$ matters through what it does to the
activations $z$ passing through it, and the most it can stretch any vector is its **operator norm** $\Vert \Delta W \Vert_{op}$, its largest singular value. Bounding that by $\rho$ gives (Lecture 4, slides 38 and 39, ≈51:02–53:23)

$$\arg\min_{\Vert \Delta W \Vert_{op} \le \rho} \langle G, \Delta W \rangle_F = -\rho \thinspace U V^\top$$

for $G = U \Sigma V^\top$. The best step uses the full allowance in *every* direction, so all its singular values equal $\rho$. This is the connection to [µP](mup-and-width-scaling.md): both want activations to move by a controlled amount, µP through
scalings and Muon through the update itself. Hashimoto calls this version **idealized Muon**, meaning the idea and not a usable algorithm (≈52:35).

Slide 39 also writes the step for scalar parameters as $-\eta G$ under the constraint $\Vert \Delta W \Vert_2 \le \eta$. Strictly, that constraint gives a *normalized* gradient step; $-\eta G$ comes from the penalized form on slide 37. (This remark is ours.)

## Newton–Schulz: orthogonalizing without an SVD

An SVD at every step is far too slow. Instead, use $G (G^\top G)^{-1/2} = U V^\top$ and compute the inverse square root by repeating (Lecture 4, slide 41, ≈55:40–58:02)

$$Y_{k+1} = \tfrac{1}{2} Y_k \left(3I - (G^\top G) Y_k^2\right)$$

where $I$ is the identity. At $Y = (G^\top G)^{-1/2}$ the bracket equals $2I$, so nothing changes: that is the fixed point. Then multiply by $G$ once. Everything is matrix multiplication, which GPUs are built for. The formulas assume square matrices, for simplicity
(≈55:40). The slides mostly spell the name "Schultz".

Muon itself runs a fifth-order version for five steps, with adjusted coefficients $a, b, c$:

$$Y_{k+1} = Y_k \left[aI - b (G^\top G) Y_k^2 + c \left((G^\top G) Y_k^2\right)^2\right]$$

**The adjusted coefficients do not converge to 1** (Lecture 4, slide 46, ≈1:02:45–1:05:08). Follow one singular value. The classical map raises 0.6 to about 0.8 and has its fixed point at exactly 1. Muon's map sends 1 to about 0.7, and values near 0.55 to about 1.2.
Repeating it makes the value bounce around 1. In exchange it is fast:

| Starting singular value | Muon after 5 steps | Classical after 5 steps |
| --- | --- | --- |
| 0.01 | 0.70 | 0.08 |
| 0.05 | 0.76 | 0.37 |
| 0.1 | 0.71 | 0.66 |
| 0.3 | 1.08 | 1.00 |
| 0.6 | 0.72 | 1.00 |

(Values read from the chart, approximate.)

![Lecture 4, slide 46 — Impact of Newton–Schulz](../raw/images/05-mup-muon-scaling-optimizers/slide-46.jpg)

*Lecture 4, slide 46 — left: Muon's map (red) misses the fixed point at 1 that the classical map (green) has. Right: it lifts small singular values within a few steps, then oscillates, while the classical version (dashed) is slow. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_04.pdf)*

## Results

- **NanoGPT speedrun** (Lecture 4, slide 42, ≈58:50): lowest loss at any given wall-clock time among Adam, two versions of DistributedShampoo, and SOAP. A step costs 142 ms, about the same as Adam's 139.
- **1.5B parameters** (same slide): ends below tuned AdamW, and matches it with 25% fewer tokens.
- **Moonshot AI's scaling study** (Lecture 4, slide 43, ≈59:37): the loss-against-compute line lies below AdamW's, equal loss costing 0.519 times the FLOPs.

![Lecture 4, slide 43 — Muon in the wild](../raw/images/05-mup-muon-scaling-optimizers/slide-43.jpg)

*Lecture 4, slide 43 — Muon's loss-against-compute line lies below AdamW's (left); Moonlight models trained with it on the MMLU frontier (right). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_04.pdf)*

**With repeated data, on the course's model**, Muon reaches 1.2602 on 30M DNA tokens for 32 epochs, against 1.2618 for AdamW, ahead of SAM and AdamH ([Quiz 6 review](17-dropout-learning-rate-schedules-ema-quiz.md), slides 35 and 55). The gain is smaller than that of light dropout, 0.0016 against 0.0024. Kotha's reason to expect it is that Muon
hardly touches sharpness or description length, so an advantage in compute-limited training should carry over (Quiz 6 review, ≈17:06–17:54).

## What large runs add

Slide 44 of Lecture 4 (≈1:00:25–1:01:13) lists the patches from "Muon is Scalable for LLM Training":

- **Weight decay.** Without it, Muon leads at first, but the decayed version overtakes at about iteration 49,000 and is 0.017 lower at iteration 66,000. This fits the
  [weight-decay lesson](weight-decay-and-effective-learning-rate.md) that norms need control. [Hyperball](hyperball.md)'s MuonH is another way to provide it.
- **Matched update sizes.** Scale by $\sqrt{\max(A, B)}$ for an $A \times B$ matrix, then by 0.2, so that Muon's updates are about as large as those AdamW makes on the other parameters. In the paper's ablation, validation loss goes from 2.812 to 2.789.
- **QK-clip**, named on the slide as part of the Kimi K2 report, and not explained.

## Why it works is not settled

**Theory:** the operator-norm argument above, which the lecture links to Bernstein and Newhouse's analysis of Shampoo. **Empirics:** Jordan observed that the updates of SGD-momentum and Adam are nearly low-rank. Orthogonalizing raises "rare directions" that are small in the update but
may be important for learning (Lecture 4, slide 45, ≈1:01:58–1:02:45).

Later papers count against the exact-orthogonality story (Lecture 4, slide 47, ≈1:05:08–1:06:39):

- **A spectral power.** Raise singular values to the power $p$, where $p = 0$ is full orthogonalization and $p = 1$ leaves them alone. Final losses in "Delving into Muon and Beyond":

  | Input to the power | $p = 0$ | $p = 1/4$ | $p = 1/2$ | $p = 1$ |
  | --- | --- | --- | --- | --- |
  | AdamW-normalized momentum | 2.879 | 2.872 | **2.870** | 2.871 |
  | plain momentum | 2.887 | 2.876 | 2.895 | 3.092 |

  In the first row, any $p$ above 0 does slightly better than 0, and even $p = 1$ is within 0.001 of the best. In the second, some orthogonalization matters a great deal.
- **Random and inverted spectra.** "Muon is Not That Special" replaces the singular values with random ones (*Kaon*), or enlarges the small ones (*Freon*). The loss curves nearly coincide with Muon's.

The common factor is that directions with small singular values get a large push. Making them all exactly equal is not required (≈1:06:39).

![Lecture 4, slide 47 — Questioning Muon](../raw/images/05-mup-muon-scaling-optimizers/slide-47.jpg)

*Lecture 4, slide 47 — left: different powers of the singular values give nearly the same loss. Right: random (Kaon) and reshaped (Freon) spectra train almost like Muon. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_04.pdf)*

## Fine-tuning a Muon model

A better pre-training loss does not guarantee a better model to fine-tune. In Li et al. 2026, Muon improves pre-training but, at
pre-training budgets of 9.6B tokens and more, gives a worse trade-off between fine-tuning loss and forgetting than AdamW
([Lecture 10](15-regularization-fine-tuning-limited-data.md), slide 107, ≈1:11:53). See [fine-tuning](fine-tuning.md).

## Related pages

[Optimizers](optimizers.md) · [Momentum and preconditioning](momentum-and-preconditioning.md) · [µP and width scaling](mup-and-width-scaling.md) · [Hyperball](hyperball.md) · [Fine-tuning](fine-tuning.md)
