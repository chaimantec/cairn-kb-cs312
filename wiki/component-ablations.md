# Component ablations: what each part of a transformer is worth

An *ablation* removes one component and measures what is lost. Lecture 1 uses the same ablation twice: as a
sample assignment, with one learning rate for all variants, and as a sample quiz question, with the best
learning rate for each. The two answers differ, which is the lesson. Source:
[Lecture 1](01-intro-deep-learning-by-prediction.md); slide numbers are PDF pages.

## The variants

Each starts from the default [d8 model](d8-model-organism.md) and changes one thing (Lecture 1, slides 56–57).

- **No prenorm:** the normalization before attention and before the MLP becomes the identity.
- **No residuals:** normalized attention is followed by normalized MLP, with no skip additions.
- **No MLP** and **no attention:** that branch returns zeros.
- **No RoPE:** queries and keys get identity rotations, so no position information is supplied.

## Results

| Variant | Final loss at LR 0.003 | Best LR of five | Final loss at best LR | Gap to baseline |
| --- | --- | --- | --- | --- |
| Baseline | 2.9267 | 0.003 | 2.9267 | 0 |
| No RoPE | 3.0671 | 0.003 | 3.0671 | +0.1403 |
| No prenorm | non-finite | 0.001 | 3.0766 | +0.1498 |
| No MLP | 3.2199 | 0.003 | 3.2199 | +0.2931 |
| No attention | 4.8641 | 0.003 | 4.8641 | +1.9373 |
| No residuals | 6.8747 | 0.03 | 6.8745 | +3.9478 |

The fixed-rate column comes from the sample assignment (Lecture 1, slide 51, ≈54:46). The tuned columns come from the quiz
answer (Lecture 1, slide 60, ≈1:05:33), where the rates tried were 3e-4, 1e-3, 3e-3, 1e-2 and 3e-2. Gaps are as printed there.

![Slide 51 — Example exploration part (a)](../raw/images/01-intro-deep-learning-by-prediction/slide-51.jpg)

*Slide 51 — six runs at one learning rate: removing residuals or attention hurts most, and no prenorm diverges. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_01.pdf)*

![Slide 60 — Answer to question 1](../raw/images/01-intro-deep-learning-by-prediction/slide-60.jpg)

*Slide 60 — answer to question 1: each variant at its own best learning rate, where no prenorm (red) now trains. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_01.pdf)*

## What to take from it

**Every component helps, but by very different amounts.** Attention matters far more than the MLP, and the
residual connections matter most of all (≈54:46).

**Without residuals nothing trains.** The final loss is about 6.9 or worse at every learning rate
tried, and the plotted curves are flat from the first evaluation. Kotha calls it "really surprising that the residuals are so important" (≈1:06:20). Yet the residual
pathway tolerates being modified; see [residual connections](residual-connections.md).

**Without prenorm the model trains, but only at lower learning rates.** It is non-finite at 0.003, 0.01 and
0.03, and close to the other variants at 0.001 (Lecture 1, slide 61). Prenorm mainly buys tolerance of a high
learning rate. Lecture 2 shows one reason why placing the norm there helps: gradients keep a similar size across layers
(Lecture 2, slide 51, ≈1:05:57; see [debugging training](debugging-training.md)). The slide's text drops the "no" and says "prenorm doesn't train at default/higher learning
rates"; the chart and the spoken explanation make clear it means the variant without it.

![Slide 61 — Commentary on question 1](../raw/images/01-intro-deep-learning-by-prediction/slide-61.jpg)

*Slide 61 — final loss against learning rate per variant; no prenorm (red) has points only at the two lowest rates. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_01.pdf)*

**Without RoPE the model does surprisingly well.** Attention with masking leaks some information about which
token is which, so a model with no positional encoding can still learn (≈1:07:52).

**No RoPE and no prenorm are nearly tied.** Their tuned losses differ by 0.0095. The version of this question
on slide 18 says to write "=" for losses within 0.01, while the version used in class (slide 56) asks for a
strict order. Lecture 2 uses the same pair to ask when a small gap is real (Lecture 2, slide 34, ≈41:14); see
[training stochasticity](training-stochasticity.md).

## How to run one well

The sample report on slide 52 of Lecture 1 is a compact model. It states what was held fixed, separates observation from
interpretation, does not rank a run that diverged, and lists its limits: one learning rate, one seed. Its next
step is to test whether a smaller rate rescues no prenorm, which is what the quiz then revealed. The general
rule is on [learning-rate sweeps](learning-rate-sweeps.md#tune-every-method-not-just-the-baseline).

![Slide 52 — Example report part (a)](../raw/images/01-intro-deep-learning-by-prediction/slide-52.jpg)

*Slide 52 — a sample report page with plots, observation, interpretation and limitations. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_01.pdf)*

## Related pages

[Residual connections](residual-connections.md) · [Norm placement](normalization-placement.md), on what prenorm does and why it helps depth (Lecture 7) · [Signal propagation](signal-propagation.md) · [Learning-rate sweeps](learning-rate-sweeps.md)
