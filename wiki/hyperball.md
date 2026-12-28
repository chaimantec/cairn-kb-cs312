# Hyperball: optimizers that hold the weight norm fixed

*Hyperball* wraps an existing optimizer so that each weight matrix keeps a constant norm throughout training. It is the practical payoff of the argument on
[weight decay and the effective learning rate](weight-decay-and-effective-learning-rate.md): if a drifting norm steals control of the learning rate, do not let it drift.
Sources: [Lecture 3](04-noisy-quadratic-model-momentum-weight-decay.md), ≈1:08:17–1:15:58, and the [Quiz 2 review](06-optimization-hyperparameter-invariants-quiz.md), questions 3 and 6; slide numbers are PDF pages of each deck. The method is from Kaiyue Wen and others,
"Fantastic Pretraining Optimizers and Where to Find Them II".

## The idea

Layer norms make the loss indifferent to the size of most weights, so fixing that size should cost little. What you gain is
that the learning rate you set is the one you get. Roger Grosse's course slides had suggested normalizing weights explicitly some years earlier, as something that was not common practice but promising
(Lecture 3, slide 41, ≈1:09:03).

## The algorithm

For a weight matrix $W_t$, let $u_t$ be the update proposed by any base optimizer, such as AdamW or Muon. With radius $R$ and learning rate $\eta_t$ (Lecture 3, slide 43, ≈1:10:34–1:11:23):

$$\widehat{u}_ t = \frac{u_t}{\Vert u_t \Vert_F}, \qquad \widetilde{W}_ {t+1} = W_t - \eta_t R \thinspace \widehat{u}_ t, \qquad W_{t+1} = R \thinspace \frac{\widetilde{W}_ {t+1}}{\Vert \widetilde{W}_ {t+1} \Vert_F}$$

In words: normalize the update, step a distance $\eta_t R$, and project back onto the sphere of radius $R$. The default radius is the Frobenius norm of the matrix at initialization,
$R = \Vert W_0 \Vert_F$, since initialization already gives signals the right scale. Wrapped versions get an H: **MuonH** and **AdamH**. The learning rate now directly
sets the size of the step relative to the weights.

## Which weights to normalize

![Lecture 3, slide 42 — Subtleties](../raw/images/04-noisy-quadratic-model-momentum-weight-decay/slide-42.jpg)

*Lecture 3, slide 42 — weights to leave alone: the output layer, the norm gains and the embeddings. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf)*

Only the internal matrices, in the attention and MLP blocks (Lecture 3, slide 42, ≈1:09:03–1:09:49). Three things keep their free norm:

- the **output layer**, whose norm sets the model's confidence;
- the **gains inside the norm layers**, which set each layer's output scale;
- the **embeddings**, whose norms may encode features such as word frequency.

## Results

![Lecture 3, slide 45 — How does it work?](../raw/images/04-noisy-quadratic-model-momentum-weight-decay/slide-45.jpg)

*Lecture 3, slide 45 — Hyperball versions reach lower loss (left), keep the norm flat (middle), and overtake AdamW late in training (right). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf)*

**Loss.** Final loss on C4, read from the chart on slide 45 of Lecture 3 (≈1:12:54), so approximate:

| Model size | MuonH | MuonW | AdamH | AdamW |
| --- | --- | --- | --- | --- |
| 130M | 3.78 | 3.79 | 3.83 | 3.855 |
| 300M | 3.43 | 3.44 | 3.46 | 3.475 |
| 520M | 3.21 | 3.215 | 3.235 | 3.245 |
| 1.2B | 3.015 | 3.04 | 3.03 | 3.055 |

The gaps are small. Hashimoto calls them "probably statistically significant" but gives no error bars. In an 8B run, the norm of MuonH's value projections stays at about 32 while that of AdamW's climbs past 200, and
MuonH's loss is higher than AdamW's until about step 26,000 and lower after that.

![Lecture 3, slide 46 — Hyperparameter transfer](../raw/images/04-noisy-quadratic-model-momentum-weight-decay/slide-46.jpg)

*Lecture 3, slide 46 — the best learning rate (stars) at depths from 4 to 512: it wanders for AdamW, drops fourfold for MuonW after 8 layers, and stays nearly put for AdamH and MuonH. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf)*

**Hyperparameter transfer.** Without the constraint, the norm drifts differently at each model size, so the best learning rate moves. With it, the best rate changes by about 1.4x between 4 and 512 layers, against
2–4x for the originals (Lecture 3, slide 46, ≈1:13:39–1:14:26). It is "still not perfect", and students test it on the course's own model in an assignment.

![Lecture 3, slide 47 — Some corroborating evidence](../raw/images/04-noisy-quadratic-model-momentum-weight-decay/slide-47.jpg)

*Lecture 3, slide 47 — EPFL's replication: optimizers on the sphere against their originals (left), compute savings (middle) and width transfer (right). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf)*

**Replication.** Hägele and others at EPFL found that putting Adam or Muon on the sphere lowers the best loss in their sweep, by a clear margin for Adam and a very small one for Muon. Their own variant, which also
learns the magnitudes, does better still (Lecture 3, slide 47, ≈1:14:26–1:15:11). When Hashimoto points to the dark red and dark blue curves as Muon and Adam
"on the sphere", those are the group's own variant by the chart's legend (MuonMD and AdamMD); the plain sphere versions are the orange and mid-blue ones.

## On the course's model

The [Quiz 2 review](06-optimization-hyperparameter-invariants-quiz.md) tests Assignment 2's Hyperball: every linear-layer matrix, the
readout included, takes an Adam-direction step and is projected back to its initial Frobenius norm; embeddings and normalization gains use
Adam at .1041 times the Hyperball learning rate; no weight decay (quiz paper, Q3 and Q6). Unlike Lecture 3's version, the readout is
normalized too.

**Across token budgets** its best learning rate falls almost along a straight line on log–log axes, from about .0137 at 0.154B tokens to
about .0078 at about 4.9B, while AdamW's rises and then falls (Quiz 2 review, slide 18). So the line can be extended. At 2.4576B tokens the
measured optimum, 0.00877, is a little below the straight-line prediction of 0.0096 (Quiz 2 review, slide 19), and at 9.83B tokens using the
predicted learning rate costs about 0.0007 in loss (Quiz 2 review, slide 18). "You can (roughly) extend the line on hyperball."

**Across widths**, in the course's baseline parametrization (not µP), its best learning rate scales as $n^p$ with $p$ between −0.56 and −0.37
over three seeds, against −0.96 for AdamW (Quiz 2 review, slide 31). The slide's reasoning is that Hyperball's step goes as one over the square root of the
width multiplier, where AdamW needed one over the multiplier. Reusing width 512's best learning rate at width 1024 costs 0.033 to 0.050,
against 0.127 for AdamW (Quiz 2 review, slide 32). So the transfer is better than AdamW's but not as good as µP's.

**When data is repeated**, it falls short of tuned AdamW. On the generalization assignment's DNA data, raising AdamW's weight decay from 0.1 to 3.2 takes the loss from 1.4057 to 1.2627. Hyperball, with no weight decay and its rate tuned to about 0.047, reaches 1.2665, most of that gain but not all ([Quiz 6 review](17-dropout-learning-rate-schedules-ema-quiz.md), slide 36).
On the quiz's coarser grid of rates it ends at 1.2718, behind both Muon and SAM (Quiz 6 review, slide 35).

## Relatives

Lecture 3 places it in a family (slide 44, ≈1:11:23–1:12:54): weight normalization, which reparametrizes a weight into direction and magnitude; nGPT, which
normalizes weights column by column; gradient descent on other manifolds, such as matrices with $W^\top W = I$; and a similar method on the spectral sphere. Several groups
arrived at such ideas at about the same time.

In Lecture 8 a second instructor uses Hyperball to illustrate a general habit: when training settles into some state by itself, such as a constant weight norm, build that state in explicitly. [Attention sinks](attention-and-attention-sinks.md) are the other example (Lecture 8, ≈49:42–50:27).

It is also an optimizer that would make no sense on a general convex problem. It exists because transformers contain layer norms, which makes it an example of
[designing optimizer and architecture together](optimizers.md#why-not-use-the-optimal-algorithms-of-convex-theory) (Lecture 3, slide 48, ≈1:15:58).

![Lecture 3, slide 48 — Optimizer architecture codesign](../raw/images/04-noisy-quadratic-model-momentum-weight-decay/slide-48.jpg)

*Lecture 3, slide 48 — the co-design cycle: dynamics suggest constraints on the model, and those constraints shape the optimizer. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_03.pdf)*

## Related pages

[Weight decay and the effective learning rate](weight-decay-and-effective-learning-rate.md) · [Optimizers](optimizers.md) ·
[Hyperparameter tuning](hyperparameter-tuning.md) · [Muon](muon.md), the base of MuonH · [µP and width scaling](mup-and-width-scaling.md), another route to transfer
