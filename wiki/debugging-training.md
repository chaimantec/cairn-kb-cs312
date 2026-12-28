# Debugging training: what to watch and what to do

A way to work when a run diverges, crawls, or merely disappoints. Hashimoto calls debugging the hardest of the four basic skills to
teach, and built this advice from months of asking experienced researchers (Lecture 2, ≈55:10). Sources:
[Lecture 2](02-hyperparameter-tuning-scaling-laws-debugging.md) and, for norms,
[Lecture 3](04-noisy-quadratic-model-momentum-weight-decay.md); slide numbers are PDF pages.

## A procedure

This order is assembled from the lecture's advice and its Marin example.

1. **Look at the loss curve**, and rule out the learning-rate schedule as the cause of its shape.
2. **Compare internal statistics with a known good control**, such as a smaller run of the same family.
3. **Find where the anomaly lives**: which layer, which component, and when it started.
4. **Ask whether it can matter.** Some quantities can grow freely without changing the model's output.
5. **Intervene gently, one change at a time.**
6. If nothing stands out, **interpolate** between a working configuration and the broken one until the behaviour flips.

## Reading loss curves

A curve that looks odd often just shows the schedule (Lecture 2, slide 49, ≈1:00:35–1:02:06). Annealing the learning rate makes the loss drop, in
roughly the shape of the annealing. Raising the rate again makes the loss rise. When a student in Lecture 3 asked why an AdamW curve
started falling again near the end, the answer was the same: the schedule (Lecture 3, ≈1:13:39).

![Lecture 2, slide 49 — What can change loss curves?](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-49.jpg)

*Lecture 2, slide 49 — the schedule's imprint: a cyclic schedule makes the loss rise and fall (top), and faster annealing makes it drop faster (bottom). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

[The noisy quadratic model](noisy-quadratic-model.md) says why. At a fixed learning rate the loss settles at a steady state set by noise, and lowering the
rate lowers that level (Lecture 3, ≈53:34–54:19).

What counts as odd depends on the field. Pre-training curves are quiet, so anomalies stand out. Reward curves in reinforcement learning wander even when
training goes well (Lecture 2, slide 48, ≈59:49). [Lecture 12](18-reinforcement-learning-deep-policy-gradients.md) explains the cause, a very noisy [policy gradient](policy-gradient.md), and shows a different sign to watch: a run whose reward collapses just as the divergence between the policy that samples and the policy being trained spikes (Lecture 12, slides 6 and 7, ≈3:57–5:31).

## What to log inside the model

| Quantity | What it tells you | Example from Lecture 2 |
| --- | --- | --- |
| Activations | whether the forward signal keeps its scale across layers | with the old initialization, activations collapse to zero in higher layers (slide 50) |
| Cotangents (gradients with respect to activations) | whether the learning signal survives the trip backwards | they widen or narrow with depth until the initialization is fixed (slide 50) |
| Parameter gradients | which layers receive updates of what size | post-norm gradients grow with depth at initialization, pre-norm ones stay flat (slide 51) |
| Attention and logit maxima | saturation | without QK norm, the maximum attention weight climbs to 1.0 before the loss turns (slide 52) |
| Parameter norms | slow drift over training | Marin's attention gates grew past 200 (slide 54) |

Activations and gradients describe one moment, so they help locate a fault. Parameters and optimizer state carry training
forward, so they show how a fault develops (Lecture 2, slides 46–47, ≈56:44–58:16).

![Lecture 2, slide 50 — Activation / cotangent tracking](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-50.jpg)

*Lecture 2, slide 50 — activations (left) and back-propagated gradients (right) by layer, with standard initialization (top) and normalized (bottom). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

![Lecture 2, slide 51 — Pre-norm layer norms](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-51.jpg)

*Lecture 2, slide 51 — gradient size by layer: post-norm (orange) grows with depth at initialization, pre-norm (blue) stays roughly flat. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

A useful default expectation is that healthy signals neither grow nor shrink systematically with depth or width (Lecture 2, ≈1:06:43).

## A leading indicator: QK norm

![Lecture 2, slide 52 — QK norm](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-52.jpg)

*Lecture 2, slide 52 — an 8B model with QK norm (green) and without (red): the maximum attention weight climbs to 1.0 just before the loss turns. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

In this 8B vision transformer, the gradient norm starts to rise only when the loss does, at about step 2,200. The maximum attention weight moves first: it climbs from about step 1,000 and
reaches 1.0 between about 1,700 and 2,200, depending on the layer. The lead is short on the slide, though Hashimoto calls it "way before". It points at the
attention inputs as a suspect. This is correlation and not proof, but it is a strong hint. Normalizing queries and keys keeps
the maximum bounded and the run stable (Lecture 2, slide 52, ≈1:07:29–1:08:59).

Hashimoto also describes the failing run's parameter norm as growing exponentially. On the slide, the *stable* run has the larger and still growing parameter
norm, so do not read that panel as a warning sign.

## An example: skipping warmup

On the d8 model, removing warmup costs about 0.1 in final loss. Of the global statistics, only one looks wrong: the activation RMS spikes to
about 62 in the first hundred steps and then settles, while parameter and gradient norms look nearly normal (Quiz 1 review, slide 18, ≈10:04).
See [warmup and learning-rate schedules](warmup-and-schedules.md).

## Which anomalies matter

Layer norm makes a model insensitive to the scale of the weights feeding it, so a rising norm need not change any output (Lecture 2, slide 53, ≈1:10:36–1:11:21).
That does not make it harmless: Lecture 3 shows that it lowers the
[effective learning rate](weight-decay-and-effective-learning-rate.md) (slide 37, ≈59:43). The question to ask is what the quantity affects, the output or
the updates.

## Worked example: Marin's attention gates

![Lecture 2, slide 54 — ”Live” example from the Marin training process](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-54.png)

*Lecture 2, slide 54 — Marin's attention-gate norm: the large run (blue) climbs off the chart while the smaller runs stay flat. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

![Lecture 2, slide 55 — Debugging steps.](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-55.jpg)

*Lecture 2, slide 55 — inside the large run: nearly all layer-0 gates are shut, and early layers contribute little to the residual stream. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

- **Anomaly:** in the large run, the norm of the gated-attention parameters climbs past 200 (Lecture 2, slide 54, ≈1:12:54).
- **Control:** the smaller ladder runs stay below about 30.
- **Localize:** 98.3% of layer-0 gates are nearly shut, and early layers add very little to the residual stream (Lecture 2, slide 55, ≈1:13:42).
- **Does it matter?** Not at once, because later layers can amplify small signals through the layer norms. Continued growth could overflow.
- **Why gate attention at all?** So that a layer can do nothing when it has nothing to read. Lecture 8 explains it under [attention sinks](attention-and-attention-sinks.md#the-cause-and-the-repairs).
- **Intervene:** light weight decay on a run already in progress, and no architectural change (≈1:14:27).

## Habits

- **Change one thing at a time.** Shipping every good idea together tells you nothing about any of them (Lecture 2, slide 56, ≈1:15:14).
- **Interpolate.** Move a working model towards the broken one in small steps, or the reverse. Hashimoto calls this among the most
  consistent advice received (≈1:16:00).
- **Train often enough to know what normal is**: how spiky, how fast norms grow, how gradients vary by layer (Lecture 2, slide 53, ≈1:09:48).

## Related pages

[Quiz 1 review](03-basic-hyperparameter-tuning-scaling-quiz.md) · [Training stochasticity](training-stochasticity.md) · [Weight decay and the effective learning rate](weight-decay-and-effective-learning-rate.md) ·
[Hyperparameter tuning](hyperparameter-tuning.md) · [Component ablations](component-ablations.md) ·
[µP and width scaling](mup-and-width-scaling.md), which derives stable initializations · [Signal propagation](signal-propagation.md), the theory of keeping signals stable across depth · [Norm placement](normalization-placement.md)
