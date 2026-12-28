# Fine-tuning

Pre-training is named for what it precedes: training on a target task with less data. This page collects what the course says about
that second stage. Source: the second part of [Lecture 10](15-regularization-fine-tuning-limited-data.md), slides 91–116,
≈56:32–1:16:30; slide N is PDF page N. Its results come from papers shown on the slides, with other models than the course's. The measurements on the course's own model are from the [Quiz 6 review](17-dropout-learning-rate-schedules-ema-quiz.md), and their citations name it.

## Why pre-train at all

"The greatest data efficiency intervention of all time" is to find a pre-training task for your target, pre-train on it, then train on
the target (Lecture 10, ≈57:19; slide 92). In "Scaling Laws for Transfer", pre-training on text is worth about 1,000 times more Python
data when Python is scarce, an advantage that vanishes as Python data grows (slide 99, ≈1:03:25–1:04:55). Better base models also
*learn faster* from fine-tuning data: larger Qwen3 models improve more per doubling of synthetic data (Han et al. 2026), and better
pre-trained chess models have steeper reinforcement-learning curves (Shen et al. 2026) (slide 100, ≈1:04:55–1:06:30). Lecture 1 gave
other examples of the same pattern; see [pre-training](pretraining.md#why-imitating-data-is-worth-so-much). Fine-tuning by reward instead of by example is the subject of [Lecture 12](18-reinforcement-learning-deep-policy-gradients.md); see [the policy gradient](policy-gradient.md).

![Lecture 10, slide 99 — Fine-tuning increases effective samples](../raw/images/15-regularization-fine-tuning-limited-data/slide-99.jpg)

*Lecture 10, slide 99 — loss on Python against Python data: the text-pre-trained model (blue) starts far below training from scratch (orange); the gap, read horizontally, is the data transferred. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_10.pdf)*

## A picture of what fine-tuning does

**In-context learning** is the simplest case: put $(x, y)$ pairs in the prompt and a large pre-trained model infers the function (slide
93, ≈58:05). Xie et al. (2021) cast it as Bayesian inference over latent concepts (slide 94, ≈58:50):

$$p(\text{output} \vert \text{prompt}) = \int_{\text{concept}} p(\text{output} \vert \text{concept}, \text{prompt}) \thinspace p(\text{concept} \vert \text{prompt}) \thinspace d(\text{concept})$$

The model need not compute this literally (≈1:00:23). The point is the split: *inferring* which concept is wanted takes few examples,
while *learning* the capability takes many (slide 95).

**Fine-tuning** does the same inference by gradient descent. Write the pre-trained model as a mixture of capabilities (slide 96,
≈1:01:09):

$$f_{\text{PT}}(y \vert x) = \Sigma_i \thinspace \alpha_i(x) \thinspace f_i(y \vert x)$$

with capabilities $f_i$ (coding, writing, poetry) and weights $\alpha_i(x)$ that infer which one an input needs. Fine-tuning can lower the
loss quickly by reweighting the $\alpha_i$ toward the target, keeping the other capabilities, and then improve the relevant $f_i$ (slide
97, ≈1:01:54–1:02:40). The picture raises three questions, taken in turn below: how to transfer pre-trained performance, how to keep it,
and how fine-tuning affects robustness (slide 102).

## Data-efficiency tricks carry over

The recipes for pre-training with limited data also work in fine-tuning. Continued pre-training of Llama 3B on 4B tokens of math, with a
smaller batch, epoching and ensembles of up to 8 models, averages 40.58 on three math benchmarks, against 39.23 for the standard recipe on
73B tokens and 24.25 for the base model (slide 101, ≈1:06:30–1:07:16). The slide calls this 17.5 times data efficiency. See
[pre-training with limited data](data-constrained-pretraining.md).

## Handing over: the learning-rate schedule

One decaying schedule across both stages leaves the fine-tuning data with a learning rate near zero, so it barely moves the model (slide
103, ≈1:08:02–1:08:50). Better is a WSD schedule, flat through pre-training and decaying over the target data, since WSD makes most of its
progress during the decay (slide 104, ≈1:09:37); the "micro-annealing" of an MAI report, raised by a student, works this way. Released
models are usually already decayed and ship without optimizer state, so in practice one re-warms and decays again, at a small cost
(slide 105, ≈1:10:22). See [warmup and learning-rate schedules](warmup-and-schedules.md).

![Lecture 10, slide 105 — 1. Transferring pre-trained performance](../raw/images/15-regularization-fine-tuning-limited-data/slide-105.jpg)

*Lecture 10, slide 105 — what usually happens: pre-training has decayed fully (red cross), so fine-tuning re-warms to a lower peak and decays again. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_10.pdf)*

## Pre-training loss does not predict fine-tunability

The base model with the lowest pre-training loss is not always the one that fine-tunes best (≈1:11:08–1:11:53):

- **Learning rate.** In Watts et al. 2026, higher pre-training learning rates, which end in flatter regions, give worse base models but
  lower loss after fine-tuning (slide 106). Lecture 6 showed the same with sharpness-aware pre-training; see
  [flat minima and SAM](flat-minima-and-sam.md#flat-pre-training-helps-fine-tuning).
- **Optimizer.** In Li et al. 2026, Muon can beat AdamW in pre-training and still trade fine-tuning loss against forgetting worse (slide
  107); see [Muon](muon.md).

Predicting which base model fine-tunes best is an open question.

## On the course's model: what to start from, and how fast

The [Quiz 6 review](17-dropout-learning-rate-schedules-ema-quiz.md) fine-tunes the [d8 model](d8-model-organism.md) on DNA from four starting points: related DNA, web text (DCLM), random nucleotides with the right frequencies ("noise"), and scratch.

- **Relevant pre-training wins, at a small learning rate.** With 3,000 sequences the best rate is 1e-5 for related DNA, 1e-4 for DCLM, 1e-3 for noise and 1e-2 for scratch (Quiz 6 review, slide 19). A large rate destroys useful features; without useful features, a large rate is needed to overwrite what is there (≈7:04). With all 30,000 sequences, related DNA reaches 1.2295, ahead of every other method in the quiz (slide 55).
- **Irrelevant pre-training helps only when there is almost no data.** At 30 sequences noise is best (1.40, against 1.68 for scratch and 2.42 for DCLM), because it at least outputs the right tokens at the right frequencies. At 30,000, scratch is best (1.2636, against 1.2649 for DCLM and 1.2676 for noise) (slides 22 and 23).

The lesson drawn: "Lower pre-training loss doesn’t imply lower fine-tuning loss when unmatched" (Quiz 6 review, slide 23).

![Quiz 6 review, slide 19 — Problem 3 - Fine-tuning](../raw/images/17-dropout-learning-rate-schedules-ema-quiz/slide-19.jpg)

*Quiz 6 review, slide 19 — the best learning rate (red ring) for each starting point: smallest for related DNA, largest for scratch. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/generalization_answer_slides.pdf)*

## Catastrophic forgetting

Fine-tuning on a new task can destroy performance on the old one (McCloskey and Cohen 1989; slide 108). It is "almost a non-issue if you
replay the original data" (slide 109, Schaul et al. 2015): mixing in samples the model generates itself kept four sequentially learned
arithmetic tasks at 100% in Marek et al. 2026 (≈1:12:38–1:13:24). That paper ties forgetting to capacity: it is worst in pre-training on
mixed data, mild when fine-tuning a model that has not seen many tokens, and somewhat larger for a heavily over-trained model
(slide 110, ≈1:13:24–1:14:13). Kotha's verdict: "Forgetting is not really an issue if you're careful about it" (≈1:16:30).

![Lecture 10, slide 109 — 2. Catastrophic forgetting](../raw/images/15-regularization-fine-tuning-limited-data/slide-109.jpg)

*Lecture 10, slide 109 — tasks learned one after another: without replay (left) each earlier task collapses; with self-generated replay (right) all stay at 100%. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_10.pdf)*

## Robustness out of distribution

For most algorithms, accuracy on a shifted test set is a near-linear function of in-distribution accuracy (slide 88, ≈51:55–53:27), so
improving the second usually suffices. The rare exception is pre-training: on iWildCam, ImageNet-pre-trained networks follow a steeper
line than those trained from scratch (slide 113, ≈1:14:59), and across many attempts the most robust intervention found is pre-training
on more *diverse* data, as CLIP's robustness shows (Fang et al. 2022; slide 114, ≈1:15:44).

## Related pages

[Lecture 10](15-regularization-fine-tuning-limited-data.md) · [Pre-training](pretraining.md) · [Pre-training with limited data](data-constrained-pretraining.md) ·
[Warmup and learning-rate schedules](warmup-and-schedules.md) · [Flat minima and SAM](flat-minima-and-sam.md) · [Muon](muon.md) · [Weight averaging and basins](weight-averaging-and-basins.md), on averaging fine-tuned models
