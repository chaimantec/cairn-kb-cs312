# Flat minima, generalization and sharpness-aware minimization

Do models in flat regions of the loss generalize better? The idea is old, the evidence is mixed, and it has still led to a useful optimizer. Source: [Lecture 6](08-sharpness-edge-of-stability-flat-minima.md), slides 58–70, ≈56:58–1:10:52; slide numbers are PDF pages. The [Quiz 3 review](09-optimization-loss-landscapes-quiz.md) adds measurements on the course's model, always labelled "Quiz 3 review", the [Quiz 6 review](17-dropout-learning-rate-schedules-ema-quiz.md) adds some with repeated data, labelled "Quiz 6 review", and Lecture 11 is named where it is the source; other slides and times are Lecture 6's.

## Three reasons to want low sharpness

*Sharpness* is the largest eigenvalue of the [Hessian](hessian-and-curvature.md).

- **Speed.** Flat regions allow larger stable steps. This is well supported; see [edge of stability](edge-of-stability.md) and [adaptive step sizes](adaptive-step-sizes.md).
- **Generalization.** Test loss is a slightly shifted copy of training loss, and a shift costs less in a wide minimum (Lecture 6, slide 60, ≈58:31–59:17). This matters when data is limited and gets repeated, so that training and validation loss part ways (Lecture 6, slide 59, ≈57:45). The course's own runs never repeat data until the generalization unit; see [pre-training with limited data](data-constrained-pretraining.md).

![Lecture 6, slide 60 — Generalization](../raw/images/08-sharpness-edge-of-stability-flat-minima/slide-60.jpg)

*Lecture 6, slide 60 — the same shift between training (black) and test (red dashed) loss costs little at the wide minimum and much at the narrow one. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_06.pdf)*

- **Description length.** [Lecture 11](16-compression-description-length-generalization.md) adds the original argument for flat minima (Hochreiter and Schmidhuber 1997): a weight in a wide valley can be specified with fewer bits, so a flat solution has a shorter description, and by the [minimum description length](minimum-description-length.md) principle it should generalize better (Lecture 11, slides 69–73, ≈47:25–51:14).

![Lecture 11, slide 73 — Motivating sharpness - MDL](../raw/images/16-compression-description-length-generalization/slide-73.png)

*Lecture 11, slide 73 — at every tolerated error the flat minimum (cyan) needs a shorter description than the sharp one (purple). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_11.pdf)*

## The evidence

| Finding | Source |
| --- | --- |
| Over 2,187 models, a sharpness measure correlated best with generalization among those shown (0.516) | Jiang et al. 2019; Lecture 6, slide 61 |
| Correlation is weak for ResNets ($\tau$ of 0.30 and 0.18) and negative for vision transformers (−0.20 and −0.23) | Andriushchenko et al. 2023; Lecture 6, slide 62 |
| Rewriting the weights without changing the function can make a global minimum as sharp as you like | Dinh et al. 2017; Lecture 6, slide 63 |

The last point is a flaw in the measure itself: sharpness is not invariant to how the model is parametrized (≈1:00:48–1:01:36).

The course's own model shows it happening in training. The logits depend on the LM head and the final RMSNorm gain only through their product, so shrinking one and growing the other changes the sharpness and not the function.
Weight decay on the head but not the gains pushes the model along that symmetry: weight decay 0, .1 and .3 give a final sharpness of about 2.5, 6 and 15 at nearly the same loss, and decaying the gains as well cuts it by about
30% (Quiz 3 review, slides 33–34, ≈18:01–18:48; [Quiz 3 review](09-optimization-loss-landscapes-quiz.md#q6-weight-decay-as-a-sharpness-knob)).

![Lecture 6, slide 62 — Fantastic Generalization?](../raw/images/08-sharpness-edge-of-stability-flat-minima/slide-62.jpg)

*Lecture 6, slide 62 — test error against sharpness: loosely rising for ResNets (left pair), falling for vision transformers (right pair). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_06.pdf)*

## Getting low sharpness

**Indirectly**: a high learning rate, since sharpness settles near $2/\eta$, or a small batch (Lecture 6, slide 64, ≈1:01:36–1:02:23). Small batches do generalize better in the studies [Lecture 11](16-compression-description-length-generalization.md) shows. In Keskar et al. (2016), large batches nearly catch up on training accuracy but stay about 3 to 4 points behind on test accuracy (Lecture 11, slide 76, ≈51:59–52:45).
In one-pass language-model training, loss is lowest at batch size 1 for all four optimizers tested. With repeated data there is an optimum, 64 sequences in one study, though Adam's $\beta_2$ has to be re-tuned with the batch size (Lecture 11, slide 77, ≈52:45–53:32). Learning-rate schedules that do not decay are a further way to stay flat, left to the assignment (Lecture 11, slide 78).

The [Quiz 6 review](17-dropout-learning-rate-schedules-ema-quiz.md) gives the assignment's outcome, on the course's model with 30M DNA tokens repeated up to 256 times. Small batches do best: 16 and 64 tie, and the loss rises from 256 on (Quiz 6 review, slide 32). A [constant or barely decaying rate](warmup-and-schedules.md#when-data-is-repeated-decay-is-what-overfits) avoids the overfitting that linear decay brings (slides 25 and 28).
And averaging the weights of a constant-rate run is flatter still, with the lowest loss; at 32 epochs the sharpness is 6,832 for the average, 15,467 for the raw weights and 100,962 for linear decay (slides 40 and 43).

![Quiz 6 review, slide 40 — Problem 6 - EMA](../raw/images/17-dropout-learning-rate-schedules-ema-quiz/slide-40.jpg)

*Quiz 6 review, slide 40 — Adam-preconditioned sharpness on a logarithmic axis: averaging the weights (left) is flattest, linear decay (right) by far the sharpest. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/generalization_answer_slides.pdf)*

![Lecture 11, slide 76 — Batch size empirics](../raw/images/16-compression-description-length-generalization/slide-76.jpg)

*Lecture 11, slide 76 — small (blue) against large (red) batches: training accuracy (dashed) converges, test accuracy (solid) does not. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_11.pdf)*

**Directly**: *sharpness-aware minimization* (SAM, Foret et al. 2020) minimizes the worst loss within a distance $\rho$ of the weights (Lecture 6, slide 65, ≈1:02:23–1:03:08):

$$\min_{w} \enspace \max_{\Vert \epsilon \Vert_p \le \rho} L_S(w + \epsilon) + \lambda \Vert w \Vert_2^2$$

where $L_S$ is the loss on the training set, $\epsilon$ a perturbation of the weights and $\lambda$ the weight decay. The worst point is estimated with one gradient step, which costs extra compute. A wide ResNet's error drops from 3.5% to 2.7% on CIFAR-10. With 80% of the labels corrupted, test accuracy is 77.9% against 26.2% for
SGD (Lecture 6, slide 66, ≈1:03:08–1:03:56).

**Its success may not be about sharpness.** SAM works best when the perturbation is computed on very few examples, and with a single example it provably minimizes the *average* loss under random perturbations, not the worst case (Lecture 6, slide 67, ≈1:03:56–1:04:42).

![Lecture 6, slide 67 — Sharpness Aware Minimization](../raw/images/08-sharpness-edge-of-stability-flat-minima/slide-67.jpg)

*Lecture 6, slide 67 — error against neighbourhood size ρ for perturbation batches of 1 to 256: the smallest batches reach the lowest error. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_06.pdf)*

**On the course's model SAM gains nothing reliable.** With repeated DNA data and a radius of 0.05, SAM ends at 1.2637 where AdamW is at about 1.262 (Quiz 6 review, slide 35). In the assignment's paired runs its mean gain of about 0.0005 over the fixed baseline has an interval that includes zero (Quiz 6 review, slide 37). "So this is a sad story for SAM, at least in our setting" (Quiz 6 review, ≈17:06).
So in this setting low sharpness went with low loss when it came from the schedule or from averaging, and not when SAM asked for it directly.

## Flat pre-training helps fine-tuning

A model in a flat region should be damaged less when it is changed afterwards. In "Sharpness-Aware Pretraining" (Lecture 6, slide 68, ≈1:06:15–1:08:32), models pre-trained with SAM forgot 22% to 35% less on three of four fine-tuning datasets, with no gain on the fourth, and lost 40% less from 4-bit quantization. Raising the pre-training learning
rate had a similar effect: a worse base model, but mostly a better trade-off after fine-tuning.

![Lecture 6, slide 68 — Application: Sharpness Aware Pretraining](../raw/images/08-sharpness-edge-of-stability-flat-minima/slide-68.jpg)

*Lecture 6, slide 68 — left, SAM (pink) keeps more of its pre-training accuracy than the baseline (blue); right, the highest pre-training learning rate (light orange) gives a worse base model but better fine-tuning. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_06.pdf)*

[Lecture 10](15-regularization-fine-tuning-limited-data.md) returns to this with Watts et al. 2026: the pre-training learning rate with
the best pre-training loss is not the one that fine-tunes best; higher rates, ending in flatter regions, fine-tune better (Lecture 10,
slide 106, ≈1:11:08–1:11:53). See [fine-tuning](fine-tuning.md).

The practical lesson is that pre-training loss does not tell you everything about a model you intend to fine-tune. How to average fine-tuned models is on [weight averaging and basins](weight-averaging-and-basins.md).

## How far to trust it

Kotha calls sharpness probably one of the softest mental models in the course, and warns that obeying it like a theorem will lead you badly wrong (≈1:08:32–1:09:18). It is best used as a source of ideas to test. He repeats the warning in Lecture 11: sharpness is "not the end all, be all" (Lecture 11, slide 80, ≈56:06).

## Related pages

[Lecture 11](16-compression-description-length-generalization.md) · [Minimum description length](minimum-description-length.md) · [Realized expressivity](realized-expressivity.md) · [Edge of stability](edge-of-stability.md) · [Adaptive step sizes](adaptive-step-sizes.md) · [The Hessian and curvature](hessian-and-curvature.md) · [Weight averaging and basins](weight-averaging-and-basins.md) · [Critical points](critical-points.md)
