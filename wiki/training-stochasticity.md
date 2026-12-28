# Training stochasticity: when is a difference real?

Train the same model twice and you get two different losses. This page covers where that randomness comes from, why it behaves
unlike ordinary noise, and how to decide whether two results differ. Source:
[Lecture 2](02-hyperparameter-tuning-scaling-laws-debugging.md), with a connection to
[Lecture 3](04-noisy-quadratic-model-momentum-weight-decay.md); slide numbers are PDF pages.

## Where it comes from

- **Data choice and order.** Each step uses a random mini-batch (Lecture 2, slide 35, ≈42:00).
- **Initialization.** Weights must start random. All-zero weights sit at a saddle point where every gradient is zero, so nothing would
  ever move, and randomness is what breaks the symmetry (Lecture 2, slide 36, ≈42:46).
- **Stochastic regularization**, such as dropout or random augmentation. It is uncommon in language modeling (Lecture 2, slide 37, ≈43:34).
- **Hardware.** GPUs are not deterministic by default (Lecture 2, ≈54:25).

## The sources do not add up

Keller Jordan varied one source at a time on CIFAR-10, with 4,000 runs for each distribution (Lecture 2, slide 38, ≈44:20–45:06).

![Lecture 2, slide 38 — Decomposing sources of randomness](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-38.jpg)

*Lecture 2, slide 38 — spread of CIFAR-10 accuracy when one source of randomness varies, or all three (red): the curves merge as training gets longer. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

For one-epoch training, varying everything gives a standard deviation of 1.33% in accuracy, and any single source gives 25–40% less *variance*. By 64
epochs, one source produces as much spread as all three together. That includes initialization, which acts only once, at the
very start.

So small perturbations must be **amplified** until they reach a common level. Hashimoto draws the consequence for mental models
(Lecture 2, slides 39–40, ≈45:53–47:26). "Gradient descent plus noise" and "Brownian motion" both predict that a small nudge stays small. A **chaotic
system** predicts what is seen: runs separate slowly until they are as different as two independent ones.

![Lecture 2, slide 39 — Mental models of deep learning randomness](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-39.jpg)

*Lecture 2, slide 39 — three mental models of SGD; in the first two small perturbations stay small, in the third they grow. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

![Lecture 2, slide 40 — Chaotic systems](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-40.jpg)

*Lecture 2, slide 40 — a chaotic system: a tiny nudge at the red line; the two trajectories stay together for a while, then have nothing in common. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

In practice this means that the *size* of a change to the seed or setup tells you little about how far apart two runs will end up. Each setting
has its own inherent level of run-to-run variation (Lecture 2, ≈47:26).

The runs differ in more than their loss: they end in different places. Averaging the weights of two default d8 runs with different seeds gives a loss of 7.795, against 2.94 for each
([Lecture 5](07-loss-landscapes-basins-river-valleys-saddle-points.md#basins-when-can-you-average-two-models), slide 12, ≈7:51–8:38). Runs that share the start of training do not separate in this way; see
[weight averaging and basins](weight-averaging-and-basins.md).

## The course's own numbers

The [Quiz 1 review](03-basic-hyperparameter-tuning-scaling-quiz.md) measured these for the default [d8 model](d8-model-organism.md):

- **Run-to-run standard deviation of the final validation loss: about 0.003** (0.002807 over ten runs varying both seeds; Quiz 1 review,
  slide 6, ≈1:36). Varying only the initialization or only the data order gives nearly the same, about 0.0026, so one source is again
  enough. Differences around 0.003 are not significant here; 0.02 is "probably a real improvement" (≈6:14).
- **Step-to-step jitter of the train loss: about 0.04**, measured over the last 2,000 steps (slide 8). It is set by the batch: it scales as
  $1/\sqrt{B}$ with batch size $B$ (slide 13) and is flat across learning rates (slide 14). The validation loss, measured on fixed data,
  hardly jitters, so it is the cleaner measurement (slide 9).
- **One changed token is enough.** Changing one token of 614.4 million moves the final loss by about 0.0012 on average at the default
  learning rate, about 0.44 of the seed standard deviation, and by about 0.0067 at three times that rate, twice the gap between fresh
  seeds (slides 47 and 50, ≈28:35–29:22). Summers and Dineen (2021) found one flipped bit of one initial parameter enough for all the variance;
  here the effect is about a third as large at a matched learning rate (slide 51).

**The scale depends on the setting.** On the generalization assignment's DNA data, loss differences between methods are much smaller, and the quiz takes 0.001 as the run-to-run standard deviation and as its tie rule, averaging three to five seeds per answer ([Quiz 6 review](17-dropout-learning-rate-schedules-ema-quiz.md), slide 2; quiz paper, page 2). The same baseline comes out between 1.2618 and 1.2623 depending on the seeds (Quiz 6 review, slides 7, 17 and 50).

## Randomness without random numbers

Full-batch gradient descent samples nothing, yet at a high learning rate its loss spikes irregularly (Lecture 2, slide 41, ≈48:11–48:58; shown again in
Lecture 3, slide 31, ≈49:44). At a low rate the same network trains almost smoothly. Lecture 3 adds that a quadratic loss cannot do this, so it is
one of the limits of the [noisy quadratic model](noisy-quadratic-model.md#limits). Lecture 5 gives a picture of what happens, bouncing between the walls of a [river valley](river-valley.md), and [Lecture 6](08-sharpness-edge-of-stability-flat-minima.md) explains the spikes: sharpness climbs until steps become unstable, the weights oscillate, and the oscillation brings the sharpness back down (Lecture 6, slides 7–10). See [edge of stability](edge-of-stability.md).

![Lecture 2, slide 41 — Slight spoilers: ‘stochastic’ behavior in deterministic training](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-41.jpg)

*Lecture 2, slide 41 — full-batch training with no randomness at all: smooth at a small learning rate (red), spiky at a large one (blue). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

## Deciding whether two results differ

1. **Know the standard deviation of your system.** Close numbers can still be clearly different. In Shazeer's GLU paper, ReLU reaches 1.997 with standard error
   0.005 and GEGLU 1.942 with 0.004. The gap looks tiny and is many standard errors wide (Lecture 2, slide 42, ≈49:44–50:30). For the course's
   [d8 model](d8-model-organism.md) it is about 0.003; see above.
2. **Pair the comparison.** The usual 95% interval is 1.96 standard errors, the standard deviation divided by $\sqrt{n}$. Two such intervals can overlap although the
   methods differ, because the intervals include variation between *test problems*, which both methods share. Compare the methods problem by problem,
   and look at the differences (Lecture 2, slide 43, ≈51:21–53:40). The gain is largest on benchmarks with few, unequal problems.
3. **Do not overdo it.** With the order of magnitude in your head, you can usually judge without a formal test and save the compute (Lecture 2, slide 44, ≈54:25).

![Lecture 2, slide 43 — Minor tip: paired significance tests](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-43.jpg)

*Lecture 2, slide 43 — paired comparison: left, different subjects before and after; right, the same subjects, so that each one's own change is visible. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

**An example from the course.** With each at its best learning rate, no RoPE reaches 3.0671 and no prenorm 3.0766, a gap of 0.0095
(Lecture 2, slide 34, ≈41:14). Hashimoto uses the pair to raise the question, and leaves the answer to your own measurement. See
[component ablations](component-ablations.md).

## Seeds and ensembles

The same two seeds decide how much an ensemble gains. On 200M tokens, ensembles whose members differ only in data order get almost all
of the benefit of varying both seeds (fitted asymptotes 3.34 and 3.32), and members that differ only in initialization a little less
(3.38) (Lecture 10, slide 52, ≈34:48–35:34). Kotha links this to the course's first experiments, in which varying one seed gave almost
all the run-to-run variance. See [pre-training with limited data](data-constrained-pretraining.md).

## Related pages

[Quiz 1 review](03-basic-hyperparameter-tuning-scaling-quiz.md) · [Hyperparameter tuning](hyperparameter-tuning.md) · [Debugging training](debugging-training.md) · [Component ablations](component-ablations.md) ·
[Noisy quadratic model](noisy-quadratic-model.md) · [Weight averaging and basins](weight-averaging-and-basins.md)
