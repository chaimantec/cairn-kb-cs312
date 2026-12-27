# Data filtering and augmentation

When data is limited, should you still throw away the bad part? And can you make more of what you have? Source: [Lecture 11](16-compression-description-length-generalization.md), slides 81–103, ≈56:54–1:14:38; slide N is PDF page N. The short answer: keep more than usual, and present it in several forms.

## Filtering depends on what you are short of

Standard pre-training filters hard. DCLM, the course's own dataset, keeps about 1.4% of the documents in its Common Crawl pool: heuristic cleaning leaves 19.9%, deduplication 13.7% and a quality classifier 1.4% (slide 83, ≈56:54–57:41). With a limited compute budget and one pass over the data, that is sensible.

With limited data and many passes it stops being so (slide 84, ≈57:41–59:12):

- **CLIP models** (Goyal et al. 2025), from a pool of 128M samples: the filtered tenth trains better at first, and the whole pool overtakes it after about 450M samples seen.
- **Language models** (Mohri et al. 2026), from a pool of 670M tokens: the best loss of each model size, on high-quality text, is

| Training set | 15M model | 80M model | 330M model | 1B model |
| --- | --- | --- | --- | --- |
| Unfiltered pool | 4.44 | 3.75 | **3.45** | **3.37** |
| English filter | **4.15** | **3.68** | 3.56 | 3.59 |
| Stop-word filter | 4.27 | **3.68** | 3.47 | 3.46 |
| Repetition filter | 4.40 | 3.82 | 3.61 | 3.58 |
| RefinedWeb filter | 4.23 | 3.88 | 3.92 | 3.93 |
| DCLM-Baseline filter | 5.22 | 5.06 | 5.20 | 5.29 |

Small models, short of capacity, do better on filtered data. From 330M parameters, the unfiltered pool wins once it is repeated enough, and the DCLM-Baseline filter is worst throughout. (The values are the ones printed in the panels' legends.)

![Lecture 11, slide 84 — Filtering](../raw/images/16-compression-description-length-generalization/slide-84.jpg)

*Lecture 11, slide 84 — left, CLIP: no filtering (blue) overtakes filtering (green) late; right, four language-model sizes: the unfiltered pool (black) moves from among the worst to the best. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_11.pdf)*

The reasoning is compression: an ideal compressor takes the useful bits of any data point and loses nothing on the rest, so more data cannot hurt (≈59:12).

## Augmentation

*Data augmentation* trains on altered copies: recoloured, rotated or cropped images, rephrased text. By the [data processing inequality](information-theory-and-compression.md#the-data-processing-inequality-and-why-augmentation-seems-to-break-it) it should add nothing. It helps a lot, which shows that models are not optimal compressors of what they are given (slides 86–87, ≈59:57–1:02:17).

- **It lets you train longer.** On real data alone a model levels off or overfits; with augmentation it can go on improving (slide 88, ≈1:02:17–1:03:04).
- **It need not make sense.** *Mixup* averages two images and their labels, and is among the most effective (slide 89, ≈1:03:04–1:04:35).
- **It is specific to its domain.** What works for images does not carry over to text, and even within vision the best choice changes with the task. Automatic search (AutoAugment) helps only somewhat, in Kotha's view; a general method is an open problem (slide 90, ≈1:04:35–1:06:07).

![Lecture 11, slide 88 — Augmentation](../raw/images/16-compression-description-length-generalization/slide-88.jpg)

*Lecture 11, slide 88 — left, flips and crops raise test accuracy; right, accuracy keeps rising with an "8b generator" (purple) while standard training (black) stalls. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_11.pdf)*

Rephrasing and distillation do the same for language models; see [pre-training with limited data](data-constrained-pretraining.md#distillation-the-big-models-are-not-needed-at-the-end).

## Why it helps: invariances

An augmentation states an *invariance* that the model has not worked out by itself, for example that flipping an image keeps its class (slide 91, ≈1:06:07–1:06:53). The alternative is to build the invariance into the architecture. Molecular models that respect rotation, translation and permutation scale better: validation loss falls with compute to the power −0.40 for eSEN against
−0.14 for an unconstrained network (slide 92, ≈1:06:53). A rotation-equivariant vision network learns from 10k examples what a standard CNN has not fully learned from 50k (slide 93). Such architectures are laborious to design. Augmentation gives a similar effect and leaves the model, the objective and the optimizer alone (slide 94, ≈1:07:40–1:08:26).

## A case where it can be written down: contrastive learning

*Contrastive learning* trains an embedding $f$ without labels by pulling together two augmentations of the same image, $x$ and $x^+$, and pushing apart augmentations of different images, $x$ and $x^-$ (slides 95–96, ≈1:08:26–1:09:59). For the *spectral contrastive loss*,

$$\mathcal{L}(f) = -2 \cdot \mathbb{E}_ {x, x^+}\left[f(x)^\top f(x^+)\right] + \mathbb{E}_ {x, x^-}\left[\left(f(x)^\top f(x^-)\right)^2\right]$$

the solution is known (HaoChen et al.). Define the similarity of two images as the chance that both are augmentations of one original $\bar{x}$, with $\mathcal{A}(x \mid \bar{x})$ the probability that augmenting $\bar{x}$ yields $x$ (slide 98, ≈1:10:46–1:11:33):

$$w_{xx'} := \mathbb{E}_ {\bar{x}}\left[\mathcal{A}(x \mid \bar{x}) \thinspace \mathcal{A}(x' \mid \bar{x})\right]$$

Up to normalization, the learned embeddings are the low-rank approximation of this infinite table, that is, its leading spectral features (slides 99–101, ≈1:12:19–1:13:51). The augmentation alone defines the table. Choosing an augmentation therefore *is* adding information: it says which data points belong together (slide 102, ≈1:13:51).

![Lecture 11, slide 95 — Detour: contrastive learning](../raw/images/16-compression-description-length-generalization/slide-95.jpg)

*Lecture 11, slide 95 — pull together two views of the same image (top), push apart views of different ones (bottom). [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_11.pdf)*

## Related pages

[Lecture 11](16-compression-description-length-generalization.md) · [Pre-training with limited data](data-constrained-pretraining.md) · [Information theory and compression](information-theory-and-compression.md) · [Minimum description length](minimum-description-length.md) · [Fine-tuning](fine-tuning.md) · [Pre-training](pretraining.md)
