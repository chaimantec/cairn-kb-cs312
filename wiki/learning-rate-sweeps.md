# Learning-rate sweeps

The learning rate sets the size of each optimization step, and sweeping it is the course's first and most
used experiment. This page covers what a sweep looks like on the
[d8 model](d8-model-organism.md), how to choose the grid, and why comparing methods at a single learning rate
misleads. Sources: [Lecture 1](01-intro-deep-learning-by-prediction.md),
[Lecture 2](02-hyperparameter-tuning-scaling-laws-debugging.md),
[Lecture 3](04-noisy-quadratic-model-momentum-weight-decay.md) and [Lecture 8](11-time-mixing-lstms-attention-ssms.md); slide numbers are PDF pages.
Times without a lecture name refer to Lecture 1.

## The reference sweep

The default model was trained at six peak learning rates. Validation loss was plotted over training, and the
final loss was plotted against the learning rate (Lecture 1, slide 49, ≈48:42).

![Slide 49 — Example runs](../raw/images/01-intro-deep-learning-by-prediction/slide-49.jpg)

*Slide 49 — the default model at six learning rates: loss during training (left) and final loss (right), best at 3e-3. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_01.pdf)*

| Peak learning rate | 1e-4 | 3e-4 | 1e-3 | 3e-3 | 1e-2 | 3e-2 |
| --- | --- | --- | --- | --- | --- | --- |
| Final validation loss | 3.483 | 3.148 | 2.977 | **2.928** | 2.951 | 3.027 |

The curve is a lopsided U. Being 30 times too low costs about 0.55 in loss, while being 10 times too high costs
about 0.10. The default of 3e-3 is the best of the six. Sweeps shown later in the lecture differ slightly (for example 2.9267 at 3e-3
and 2.9611 at 1e-2 on slide 62), so treat the third decimal as specific to the run.

Kotha presents this as the simplest way to study a black box. You need not know how the internals work; you
turn one external knob and record the loss, and that is a first layer of understanding (≈49:27–50:13).

## Choosing the grid, and knowing when to stop

Asked how to tell when enough learning rates have been tried, Kotha gives a rule of thumb from experience:
points spaced about **3x apart** give a reasonable curve (≈59:22). Runs are limited, so the real question is
which experiment is most informative. With 30 runs left and an optimum already visible, more points on the
same curve teach little, even though a surprise between points cannot be ruled out (≈1:00:08).

**The spacing depends on the model.** Lecture 8 shows a case where a coarse grid gives a false negative. On a recall task (MQAR), Mamba with model dimension 512 reaches full accuracy at a learning rate of 0.0003, 0.92 at 0.0002, and zero at 0.0001 and 0.0005. A typical grid with steps of nearly 5x jumps over that window, while attention trains almost anywhere
(Lecture 8, slide 52, ≈1:16:01–1:16:48).

![Slide 52 — Pitfalls in probe based capacity measures](../raw/images/11-time-mixing-lstms-attention-ssms/slide-52.jpg)

*Lecture 8, slide 52 — accuracy against learning rate: the dashed lines are a typical grid, and Mamba's peak (orange) falls between them. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_08.pdf)*

## Tune every method, not just the baseline

Comparing methods at the baseline's best learning rate can give the wrong answer. In the sample assignment,
the transformer without prenorm diverged at 0.003 and looked like a total failure. In the quiz, where each
variant had its own sweep, it reached 3.0766 at 0.001, only 0.15 behind the baseline (Lecture 1, slides 60–61, ≈1:05:33).

![Slide 60 — Answer to question 1](../raw/images/01-intro-deep-learning-by-prediction/slide-60.jpg)

*Slide 60 — answer to question 1: each variant at its own best learning rate, where no prenorm (red) now trains. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_01.pdf)*

![Slide 61 — Commentary on question 1](../raw/images/01-intro-deep-learning-by-prediction/slide-61.jpg)

*Slide 61 — final loss against learning rate per variant; no prenorm (red) has points only at the two lowest rates. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_01.pdf)*

The sample report states the principle: "A learning rate that works for the reference need not work for an
ablation", and each method should get "the same search budget" (Lecture 1, slide 52). The full comparison is on
[component ablations](component-ablations.md).

![Slide 52 — Example report part (a)](../raw/images/01-intro-deep-learning-by-prediction/slide-52.jpg)

*Slide 52 — a sample report page with plots, observation, interpretation and limitations. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_01.pdf)*

The [Quiz 5 review](14-depth-width-looped-transformers-moe-quiz.md#b-improving-the-router) shows how far apart the best rates can be. Four changes to a mixture-of-experts
router, each swept over seven rates, had their best runs at .003, .0045, .006 and .009; the winner, an auxiliary balancing loss, was
still improving at .009, where the other three had already turned up. At the baseline's .003 alone it would still have come first,
but by about 0.006 instead of 0.025 (Quiz 5 review, slide 27, values at .003 read from the chart; see [mixture of experts](mixture-of-experts.md#on-the-courses-model)).

Schedules need their own sweeps too. In the [Quiz 6 review](17-dropout-learning-rate-schedules-ema-quiz.md), the best peak for a constant rate is 0.0003 and for linear decay 0.003 to 0.01, and at the shared rate of 0.003 the ranking of the schedules is quite different from the tuned one (Quiz 6 review, slides 25, 28 and 29; see [warmup and schedules](warmup-and-schedules.md#when-data-is-repeated-decay-is-what-overfits)).

A second reason to use more than one rate is to see whether a conclusion is robust. In the
[residual-connection](residual-connections.md) experiments, the ranking of two noise levels flips between
0.003 and 0.03 (≈57:48).

## Does the best learning rate transfer?

The number does not. That 3e-3 gives 2.93 is specific to this model. What transfers is the procedure: sweep an
8-layer, a 12-layer and a 24-layer model, plot the best learning rate against depth, and look for a pattern.
Kotha says that for pre-training validation loss many such relationships are clean, and defers the details to
Assignment 2 (≈50:13–51:00). The other half of the answer is that knowing which hyperparameters are sensitive,
and how they scale, is a way of working that carries over to other domains (≈51:45).

Lecture 2 shows such a pattern measured at larger scale. In the Step Law study the best learning rate falls as the model
grows and rises with the amount of data (Lecture 2, slide 17, ≈20:18); see
[hyperparameter tuning](hyperparameter-tuning.md#the-optimum-moves-with-scale).

## Why the curve has this shape

On a log axis, loss against learning rate is roughly a parabola, which is why points a constant factor apart work well
(Lecture 2, slide 15, ≈17:13–17:58). The [noisy quadratic model](noisy-quadratic-model.md) gives a reason for both sides of the U in a
simplified setting. Too low a rate has not converged when training ends. Too high a rate leaves a large steady-state error
from gradient noise, and past a stability limit it diverges (Lecture 3, slides 19–20, ≈28:00–30:20).

The learning rate you set is also not always the one you get. As weight norms grow, the
[effective learning rate](weight-decay-and-effective-learning-rate.md) shrinks (Lecture 3, slide 37, ≈59:43).

## Related pages

[Hyperparameter tuning](hyperparameter-tuning.md) · [The d8 model organism](d8-model-organism.md) · [Component ablations](component-ablations.md) ·
[Prediction as understanding](prediction-as-understanding.md) · [µP and width scaling](mup-and-width-scaling.md)
