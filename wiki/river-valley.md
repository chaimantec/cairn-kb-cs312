# The river valley: why training oscillates

At a high learning rate, training does not slide smoothly downhill. It bounces between the steep walls of a valley while drifting along the river at the bottom. This picture explains why loss curves plunge when the learning rate drops, and why averaging
weights helps. Sources: [Lecture 5](07-loss-landscapes-basins-river-valleys-saddle-points.md), [Lecture 6](08-sharpness-edge-of-stability-flat-minima.md), the [Quiz 1 review](03-basic-hyperparameter-tuning-scaling-quiz.md) and the [Quiz 3 review](09-optimization-loss-landscapes-quiz.md); slide numbers are PDF pages, and times without a source are from Lecture 5.

## The picture

Divide the directions of parameter space by their curvature, the eigenvalues of the [Hessian](hessian-and-curvature.md) (Lecture 5, slides 8 and 38, ≈4:44–6:17, ≈37:54):

- **The valley** is the set of sharp directions. A large step overshoots the bottom and lands on the opposite wall.
- **The river** is the set of flat directions. Progress there is steady, and it is the progress that matters.

![Lecture 5, slide 8 — Loss landscape geometry](../raw/images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-8.jpg)

*Lecture 5, slide 8 — the green path bounces between the walls and moves downstream; the red one slides smoothly down a wall. Real training looks more like the green one. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_05.pdf)*

It is a picture and not a measurement. Real spectra have millions of directions, and no single one is "the river". The few large eigenvalues are roughly valley-like and the many small ones roughly river-like (≈1:11:53–1:12:39).

## Evidence that it oscillates

In full-batch gradient descent, the cosine similarity of successive gradients falls from about 1 to about −0.9 within 25 iterations: each step nearly undoes the last. Yet the distance from the starting point keeps growing. SGD shows the same more faintly, because
random noise hides it (Xing et al. 2018; Lecture 5, slide 43, ≈40:13–41:46).

![Lecture 5, slide 43 — Averaging within a pre-training run](../raw/images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-43.jpg)

*Lecture 5, slide 43 — full-batch descent (left): successive gradients end up almost opposite (top), while the weights keep moving away from the start (bottom). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_05.pdf)*

## The theory behind it

For a quadratic with curvature $h$, gradient noise $c$, learning rate $\alpha$ and batch size $B$, the expected loss settles at a *steady-state risk* $\frac{\alpha c}{2B(2-\alpha h)}$, however long you train (Lecture 5, slide 40, ≈38:41; see the
[noisy quadratic model](noisy-quadratic-model.md)). Polyak's two classical remedies are the two things people do in practice (Lecture 5, slide 41, ≈38:41–40:13):

1. **Decay the learning rate.** The steady state shrinks with $\alpha$.
2. **Average the iterates.** The average of points on both walls lies near the river. In theory the error then goes to zero even at a constant learning rate.

![Lecture 5, slide 41 — Theoretical intuition for gradient descent](../raw/images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-41.jpg)

*Lecture 5, slide 41 — the average of iterates that jump across a bowl lies near its bottom. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_05.pdf)*

A quadratic with one sharp and one flat direction *is* a river valley, so the two models agree. The loss drop at the end of a schedule does not favour one over the other (≈43:17–44:03).

## Hidden progress and learning-rate schedules

At a high learning rate the loss you measure is that of a point up on the wall. How far downstream you have come is **hidden** until the rate drops (Lecture 5, slide 44, ≈42:31). Hence:

- A warmup-stable-decay run looks worse than a cosine run, and then catches up in its short decay (Lecture 5, slide 44). On the [d8 model](d8-model-organism.md), a decay over the last 20% comes within 0.02 of linear decay (Quiz 1 review, slide 20).
- During the stable phase, checkpoints far apart can have almost the same loss, and still reach clearly different losses once each is cooled down (≈51:48).
- **Rewarming should be nearly free.** Raise the rate again and you return to the walls and continue downstream. In Wen et al. (2024), one run with three decays roughly matches three separate cosine runs (Lecture 5, slide 45, ≈44:49).

![Lecture 5, slide 45 — Implications for learning rate schedule](../raw/images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-45.jpg)

*Lecture 5, slide 45 — one learning-rate schedule with three decays (blue) reaches about the same loss as three separate cosine runs (stars). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_05.pdf)*

## Estimating the loss at many token budgets

A checkpoint from the middle of a run understates the model, so the naive way to plot loss against tokens is a separate run per budget. Three cheaper options (Lecture 5, slides 48–51, ≈47:55–51:02):

| Option | How | Weakness |
| --- | --- | --- |
| Shared stable phase, short cooldowns (MiniCPM) | branch a brief decay at each budget | one peak learning rate for all budgets, though the best one falls with the horizon |
| Horizon-free schedule (WSqD) | lower the stable rate as the inverse square root of the step, then decay | still needs a cooldown per budget |
| Polyak averaging | average recent weights, no decay | the lecture reports no result |

![Lecture 5, slide 50 — Case study: multiple token horizons](../raw/images/07-loss-landscapes-basins-river-valleys-saddle-points/slide-50.jpg)

*Lecture 5, slide 50 — a flat stable phase (WSD) against one that shrinks as the inverse square root of the step (WSqD), which ends slightly lower at all four horizons. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_05.pdf)*

## The central flow: an equation for the river

Lecture 6 makes the picture quantitative. The *central flow* is an equation for the averaged path, the one along the river, and it predicts real training well (Lecture 6, slides 19–26). It also explains the gap between the two heights: the oscillation adds a known amount to the loss, so the
flow can recover both the loss at the river and the higher loss you measure (Lecture 6, slide 26, Lecture 6 ≈23:17–24:49). See [edge of stability](edge-of-stability.md#the-central-flow).

![Lecture 6, slide 26 — River valley predictions](../raw/images/08-sharpness-edge-of-stability-flat-minima/slide-26.jpg)

*Lecture 6, slide 26 — middle: the loss at the river (solid black) against the measured loss (blue) and its predicted average (dashed). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_06.pdf)*

The walls are not fixed either. The valley's sharpness rises and falls around $2/\eta$, where $\eta$ is the learning rate, so a run moves up and down the walls as well as across (Lecture 6, slide 27, Lecture 6 ≈25:34). When the learning rate is lowered, two things happen: the swings shrink, which brings the run closer to the
river, and the landscape gets sharper, because the threshold rises (Lecture 6 ≈27:13–28:01).

## On the course's model

The [Quiz 3 review](09-optimization-loss-landscapes-quiz.md) measures these ideas on the [d8 model](d8-model-organism.md) with Assignment 3's experiments:

- **A learning-rate change leaves a transient** that fades over about $1/(\eta\lambda)$ updates, with $\eta$ the learning rate and $\lambda$ the weight decay: about 3,300 at the defaults (Quiz 3 review, slide 9). A temporary
  dip in the rate gives a large temporary gain, the run dropping down the walls, and after the rate returns the run is *behind* for thousands of updates.
- **The lasting cost follows the area removed.** Two dips that remove the same area of learning rate, one deep and short and one shallow and long, have very different troughs but the same overshoot (Quiz 3 review, slide 21).
  Assignment 3 fits about $4 \times 10^{-5}$ in loss per update of peak learning rate removed; a cooldown followed by a gradual ramp back up costs about 0.01 more than an instant jump back (Quiz 3 review, slide 24).
- **A rate that was too high hides a deficit.** A run launched four times too high and corrected mid-run is *ahead* of the correct run for a while, because its larger weights make the corrected rate act like an early cooldown,
  and then behind once the real cooldown comes (Quiz 3 review, slides 10–11). Raising a rate that was too low late in a run is worse than leaving it alone (Quiz 3 review, slide 13).
- **Averaging against decaying.** At a constant rate an EMA of the weights closes about 73% of the gap to linear decay, and still prefers the lowest peak rate tried. Under a decay, the EMA stays ahead of the raw weights until the
  rate is below about a tenth of its peak (Quiz 3 review, slides 15, 16 and 19).
  With repeated data the order reverses, and the EMA beats every decaying schedule, because a decay also lets the run into sharper regions, where it overfits ([Quiz 6 review](17-dropout-learning-rate-schedules-ema-quiz.md), slides 40 and 46); see
  [weight averaging and basins](weight-averaging-and-basins.md#averaging-along-one-run-is-a-different-effect).

## What the picture leaves open

Why does the river get *deeper* while you bounce around at the top? A student asked in Lecture 5, and Kotha deferred the answer to the next lecture (≈52:35–53:20). Lecture 6 predicts the descent with the central flow, but the reason why sharpness tends to rise in the first place is unknown (Lecture 6, slide 56). And averaging within a run does not capture everything that averaging can do: see
[weight averaging and basins](weight-averaging-and-basins.md#averaging-along-one-run-is-a-different-effect).

## Related pages

[Warmup and learning-rate schedules](warmup-and-schedules.md) · [Noisy quadratic model](noisy-quadratic-model.md) · [The Hessian and curvature](hessian-and-curvature.md) ·
[Edge of stability](edge-of-stability.md) · [Weight averaging and basins](weight-averaging-and-basins.md) · [Debugging training](debugging-training.md)
