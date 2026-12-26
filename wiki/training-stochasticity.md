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

## Randomness without random numbers

Full-batch gradient descent samples nothing, yet at a high learning rate its loss spikes irregularly (Lecture 2, slide 41, ≈48:11–48:58; shown again in
Lecture 3, slide 31, ≈49:44). At a low rate the same network trains almost smoothly. Lecture 3 adds that a quadratic loss cannot do this, so it is
one of the limits of the [noisy quadratic model](noisy-quadratic-model.md#limits). The explanation is left to later lectures.

![Lecture 2, slide 41 — Slight spoilers: ‘stochastic’ behavior in deterministic training](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-41.jpg)

*Lecture 2, slide 41 — full-batch training with no randomness at all: smooth at a small learning rate (red), spiky at a large one (blue). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

## Deciding whether two results differ

1. **Know the standard deviation of your system.** Close numbers can still be clearly different. In Shazeer's GLU paper, ReLU reaches 1.997 with standard error
   0.005 and GEGLU 1.942 with 0.004. The gap looks tiny and is many standard errors wide (Lecture 2, slide 42, ≈49:44–50:30). The lecture does not
   give the figure for the course's [d8 model](d8-model-organism.md); measuring it is an Assignment 1 exercise.
2. **Pair the comparison.** The usual 95% interval is 1.96 standard errors, the standard deviation divided by $\sqrt{n}$. Two such intervals can overlap although the
   methods differ, because the intervals include variation between *test problems*, which both methods share. Compare the methods problem by problem,
   and look at the differences (Lecture 2, slide 43, ≈51:21–53:40). The gain is largest on benchmarks with few, unequal problems.
3. **Do not overdo it.** With the order of magnitude in your head, you can usually judge without a formal test and save the compute (Lecture 2, slide 44, ≈54:25).

![Lecture 2, slide 43 — Minor tip: paired significance tests](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-43.jpg)

*Lecture 2, slide 43 — paired comparison: left, different subjects before and after; right, the same subjects, so that each one's own change is visible. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

**An example from the course.** With each at its best learning rate, no RoPE reaches 3.0671 and no prenorm 3.0766, a gap of 0.0095
(Lecture 2, slide 34, ≈41:14). Hashimoto uses the pair to raise the question, and leaves the answer to your own measurement. See
[component ablations](component-ablations.md).

## Related pages

[Hyperparameter tuning](hyperparameter-tuning.md) · [Debugging training](debugging-training.md) · [Component ablations](component-ablations.md) ·
[Noisy quadratic model](noisy-quadratic-model.md)
