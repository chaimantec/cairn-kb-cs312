# Minimum description length

*Minimum description length* (MDL) is the principle that the best model minimizes two costs together: the bits needed to describe the data given the model, and the bits needed to describe the model. [Lecture 11](16-compression-description-length-generalization.md) uses it as one mental model behind regularization, architecture and flat minima. Slide numbers and times are Lecture 11's unless another
session is named; slide N is PDF page N.

## The objective

For a model $h$ that defines a distribution $Q_h$, with data from $P$ (slides 46–47, ≈29:41–31:16):

$$\text{MDL}(h) = H(P, Q_h) + K(Q_h)$$

The first term is the usual [cross-entropy loss](information-theory-and-compression.md), and the second is the model's description length, ideally its [Kolmogorov complexity](kolmogorov-complexity-and-solomonoff-induction.md). The principle is what remains of Solomonoff induction once one gives up averaging over all programs, which cannot be computed.

This has the form of [regularization](bias-variance-and-double-descent.md): training loss plus a penalty. The difference is that MDL tells you what the penalty should measure. Since the true complexity cannot be computed either, everything depends on the stand-in, and "Different definition of description length give different methods" (slide 47).

## Four stand-ins for description length

| Stand-in | What it suggests | Verdict in the course |
| --- | --- | --- |
| Parameter norm | [weight decay](weight-decay-and-effective-learning-rate.md) | one of its original interpretations (Van Camp and Hinton 1993; slide 48, ≈31:16–32:03) |
| Parameter count | small models | poor: bigger models keep generalizing better, and an ensemble of eight 300M models distills into one 300M model (slide 51, ≈32:50–33:37) |
| Number of *distinct* parameters, with runtime counted apart | looping, small vocabularies, extra tokens | promising when data is repeated, with limited evidence |
| Bits of precision the weights need | flat minima, quantizable models | a motivation for [low sharpness](flat-minima-and-sam.md), with known exceptions (slides 69–73, slide 80) |

## Runtime is not description

A parameter count fixes two things at once, how long the model's description is and how much computation it does. The ideal learner is charged only for the first. So Lecture 11 proposes to "maximize runtime subject to description length" (slides 52–53, ≈33:37–35:09; the observation is credited to Minhak).

![Lecture 11, slide 53 — Motivating description length](../raw/images/16-compression-description-length-generalization/slide-53.png)

*Lecture 11, slide 53 — ordinary scaling grows runtime and description together (left); the proposal grows only runtime (right). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_11.pdf)*

| Axis | Method | In one pass over the data | When data is repeated |
| --- | --- | --- | --- |
| Depth | Looping: reuse a layer | worse, by 0.04 to 0.13 on the course's model (slide 56) | better at high compute: 2.2 times less compute for the same loss (slide 57) |
| Width | [Mixture of experts](mixture-of-experts.md): the reverse trade, a longer description at the same runtime | better, by 0.04 on the course's model (slide 59) | degrades faster than a dense model without dropout (slide 60) |
| Sequence | Smaller vocabulary: more tokens for the same text | worse: 128K is best | 32K beats 128K beyond about 8 passes (slide 63) |
| Sequence | Pause tokens, chain of thought | open for pre-training | open for pre-training (slides 64–65) |

The pattern fits the theory: what adds runtime helps most when data is scarce, and what adds description helps when data is plentiful. Kotha presents it as a guide to experiments, warns that the evidence is thin in places (the vocabulary study is a blog post, ≈39:45), and leaves looping and experts to be re-tested in the assignment (slide 61).

![Lecture 11, slide 57 — Looping](../raw/images/16-compression-description-length-generalization/slide-57.jpg)

*Lecture 11, slide 57 — with repeated data, one loop (black, top) starts to overfit while higher loop counts keep improving. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_11.pdf)*

The cost of long runtimes at serving time can be avoided by [distilling](data-constrained-pretraining.md#distillation-the-big-models-are-not-needed-at-the-end) the finished model into a small one (≈45:54–46:40).

## Flat minima need fewer bits

Describe a weight by halving its range again and again, one bit per halving, until every value left gives a low loss. In a flat valley a few bits are enough; in a sharp one many are needed (slides 70–71, ≈48:10–49:42). So at the same parameter count the flatter solution has the shorter description, whatever error is tolerated (slide 73, ≈50:27). Hochreiter and Schmidhuber made this argument in 1997 (slide 69).
Quantization is the same idea at work: a model that survives being stored in INT4 has a short description (slide 72, ≈49:42–50:27).

![Lecture 11, slide 71 — Motivating sharpness - MDL](../raw/images/16-compression-description-length-generalization/slide-71.jpg)

*Lecture 11, slide 71 — two bits locate the flat minimum, five the sharp one. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_11.pdf)*

## Related pages

[Lecture 11](16-compression-description-length-generalization.md) · [Kolmogorov complexity and Solomonoff induction](kolmogorov-complexity-and-solomonoff-induction.md) · [Information theory and compression](information-theory-and-compression.md) · [Bias, variance and double descent](bias-variance-and-double-descent.md) · [Flat minima and SAM](flat-minima-and-sam.md) ·
[Pre-training with limited data](data-constrained-pretraining.md) · [Depth versus width](depth-versus-width.md) · [Mixture of experts](mixture-of-experts.md) · [Quiz 6 review](17-dropout-learning-rate-schedules-ema-quiz.md)
