# Hyperparameter tuning

A *hyperparameter* is any choice made by hand rather than learned from data: optimizer, learning rate, architecture, or
the setting of the experiment itself. This page collects why the course treats tuning as basic hygiene, which
settings to tune, how the optimum moves, and how to afford the search. Sources:
[Lecture 1](01-intro-deep-learning-by-prediction.md), [Lecture 2](02-hyperparameter-tuning-scaling-laws-debugging.md) and
[Lecture 3](04-noisy-quadratic-model-momentum-weight-decay.md); slide numbers are PDF pages.

## The reason to tune: attribution

An experiment bundles many choices and returns one number. When it fails, you learn only that *at least one* choice was bad
(Lecture 2, slide 6, ≈6:20). To say "my idea caused this", every other choice has to be near its best, for your method *and* for the
baseline (Lecture 2, ≈7:06).

![Lecture 2, slide 6 — Hyperparameters](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-6.png)

*Lecture 2, slide 6 — many choices go into the black box and one outcome comes out, so a failure cannot be traced to a single choice. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

Skipping this has produced wrong conclusions, not just imprecise ones:

| What was believed | What tuning showed | Where |
| --- | --- | --- |
| Differentially private SGD does not work for language models | It works with batches of 512 and up and learning rates near 1e-3 to 2e-3: BLEU above 60, against 12.79 at batch 32 and 1e-3 | Lecture 2, slide 9, ≈9:24 |
| Repeating data stops helping, whatever the model size | With tuned regularization (weight decay 0.8 to 3.2), loss keeps falling as the model grows | Lecture 2, slide 11, ≈11:43 |
| The Mars optimizer trains about twice as fast as AdamW | AdamW matches it once its learning rate goes from 6e-4 to 8e-3 | Lecture 2, slide 12, ≈13:17 |
| Lion beats AdamW | Hashimoto says only at high weight decay (the slide plots AdamW only up to 0.2). At each one's best, AdamW is slightly ahead | Lecture 2, slide 12, ≈13:17 |
| A transformer without prenorm cannot train | It trains at a learning rate three times lower | Lecture 1, slide 61, ≈1:05:33 |
| Mamba cannot do a recall task (what a coarse sweep would report) | It can, in a narrow window of learning rates; see [learning-rate sweeps](learning-rate-sweeps.md#choosing-the-grid-and-knowing-when-to-stop) | Lecture 8, slide 52, ≈1:16:01 |

![Lecture 2, slide 9 — Doing the “obvious” thing (DP-SGD)](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-9.jpg)

*Lecture 2, slide 9 — BLEU for DP-SGD over learning rate and batch size: the typical settings (lower left) fail and the upper right block works. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

![Lecture 2, slide 11 — Case study 2: repeating data](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-11.jpg)

*Lecture 2, slide 11 — the same experiment with tuned regularization (purple): loss now keeps falling with model size. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

Lecture 10 presents this experiment in full, with the tuned weight decays (0.8 to 3.2) and its scaling law; see [pre-training with limited data](data-constrained-pretraining.md).

![Lecture 2, slide 12 — Case Study 3: AdamW alternatives](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-12.jpg)

*Lecture 2, slide 12 — left, AdamW with a tuned learning rate (red) matches Mars (blue); right, AdamW and Lion each have their own best weight decay. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

## What to tune

1. **Learning rate.** If only one thing can be tuned, this is it (Lecture 2, ≈7:06). See [learning-rate sweeps](learning-rate-sweeps.md).
2. **Whatever interacts with it**, above all batch size. Weight decay belongs here too: in one-pass pre-training it works mainly by changing the
   [effective learning rate](weight-decay-and-effective-learning-rate.md), so tuning one can stand in for tuning the other (Lecture 3, ≈1:16:43).
3. **Whatever your change makes unusual.** The private-training case needed batch sizes and learning rates outside the range people normally try.

Warmup interacts with the learning rate too: on the d8 model, longer warmup raises the best learning rate, and the best warmup is about
20-30% rather than the default 1% (Quiz 1 review, slide 28); see [warmup and learning-rate schedules](warmup-and-schedules.md).

Momentum parameters usually matter little. Model size and step count matter a lot, but they change the compute budget and so are normally
fixed before tuning starts (Lecture 2, ≈7:52).

The full list for the course's default model has 21 settings (Lecture 2, slide 13), reproduced on
[the d8 model organism](d8-model-organism.md). Searching all of them blindly would be hopeless. It is feasible because the community
has found good defaults, and because most settings can be tuned nearly independently (Lecture 2, ≈14:52–15:39).

## What the surface looks like

StepFun's *Step Law* study mapped final loss over learning rate and batch size with an unusually large compute budget
(Lecture 2, slides 14–16).

- **Against log learning rate, loss is roughly a parabola.** Evenly spaced points in log space, for example 3x apart, are enough to
  find the bottom (Lecture 2, slide 15, ≈17:13–17:58).
- **Learning rate and batch size are correlated.** The contours are tilted ellipses, so moving one means moving the other
  (Lecture 2, slide 16, ≈19:29).
- **Common defaults are safe but not optimal.** The usual $10^{-3}$ for AdamW is never terrible, yet the loss it leaves on the table can flip a
  close comparison (Lecture 2, ≈18:44).

![Lecture 2, slide 15 — First step: how does performance change with LR and BS?](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-15.jpg)

*Lecture 2, slide 15 — slices through the loss surface: every one is a U, and its lowest point shifts from panel to panel. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

![Lecture 2, slide 16 — A 2d version of this surface](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-16.jpg)

*Lecture 2, slide 16 — the full surface as contours: a tilted bowl, with several published rules marked against the true minimum. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

## The optimum moves with scale

Repeating the search at different sizes gives different answers. In the Step Law study the best learning rate falls with model size and
rises with dataset size, while the best batch size follows dataset size alone (Lecture 2, slide 17, ≈20:18). The fitted rules, for model size $N$ and
dataset size $D$ (Lecture 2, slide 32), are

$$\text{learning rate} = 1.79 \thinspace N^{-0.713} D^{0.307}, \qquad \text{batch size} = 0.58 \thinspace D^{0.571}$$

![Lecture 2, slide 17 — How does this change with model size / data size?](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-17.jpg)

*Lecture 2, slide 17 — left, the best learning rate depends on data size and model size (colour); right, the best batch size depends on data size only. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

Treat them as one group's fit. The same slide lists six other published rules, and Hashimoto's comment is that they "totally disagree"
(Lecture 2, ≈38:47). There are two ways out of re-tuning at every size: find a scaling rule that holds in your setting, or
change the training so that the optimum stays put. Lecture 3's [Hyperball](hyperball.md) is an example of the second.

On the course's d8 model, Assignment 2 found the same kind of bend. Fitted against batch size, the best learning rate follows a power law
from batch 8 to 64 and then falls below it, so the extrapolated rate costs 0.130 in loss at batch 256, while the best weight decay keeps
to its own power law (Quiz 2 review, slide 34). At batch 512 the better way to adapt was to scale the weight decay, not the learning rate
(Quiz 2 review, slide 35); see [weight decay and the effective learning rate](weight-decay-and-effective-learning-rate.md#the-product-of-learning-rate-and-weight-decay-on-the-courses-model).

## Affording it

- **Make the optimum stay put.** With the right multipliers, initializations and per-layer learning rates, one base learning rate can be tuned on a small model and reused on a wider
  one; see [µP and width scaling](mup-and-width-scaling.md) (Lecture 4, ≈13:18).
- **Tune at a small scale.** It is better to run a smaller model that you can tune than a larger one that you cannot (Lecture 2, ≈24:55).
- **Fuse runs with `vmap`.** Runs of a small model that differ only in a value such as the learning rate can be batched together, which saves
  the overhead of launching GPU kernels. It requires the matrix shapes to be identical (Lecture 2, slide 19, ≈22:35–23:20).
- **Rely on experience.** Hashimoto offers no procedure on purpose. Which variables are sensitive depends on the setting, and learning
  that is part of the job (Lecture 2, ≈24:07).

![Lecture 2, slide 19 — One final trick: vmapping](../raw/images/02-hyperparameter-tuning-scaling-laws-debugging/slide-19.png)

*Lecture 2, slide 19 — kernel launch overhead between short kernels, and vmap running one function over many inputs at once. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_02.pdf)*

## Related pages

[Quiz 1 review](03-basic-hyperparameter-tuning-scaling-quiz.md) · [Quiz 2 review](06-optimization-hyperparameter-invariants-quiz.md) · [Learning-rate sweeps](learning-rate-sweeps.md) · [Scaling laws](scaling-laws.md) · [Training stochasticity](training-stochasticity.md) ·
[The d8 model organism](d8-model-organism.md) · [Noisy quadratic model](noisy-quadratic-model.md) · [µP and width scaling](mup-and-width-scaling.md)
