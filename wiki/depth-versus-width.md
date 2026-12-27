# Depth versus width

Given a budget of parameters or compute, should a network be deep or wide? Theory says depth, by an exponential margin. Experiments say that it hardly matters, as long as you avoid the extremes. This page gives both sides. Source: [Lecture 9](13-depth-vs-width-transformer-bottlenecks.md), part 1. The measurements on the course's own model come from the [Quiz 5 review](14-depth-width-looped-transformers-moe-quiz.md), and their citations name it.

## What theory says

**One hidden layer can already approximate everything.** This is the universal approximation theorem: with enough hidden units and any activation that is not a polynomial, a network can come as close as you like to any continuous function on a compact set (slide 5, ≈2:25). It does not help you choose an architecture, because the number of units can be
exponential in the input dimension (slide 7, ≈6:16).

**Depth is exponentially more economical for some functions.** Telgarsky (2016) constructs a network of depth $2k^3 + 8$ and width 3 that no network of depth at most $k$ can approximate unless its width is at least $2^k$ (slide 10, ≈10:09–11:42). The reason can be put in one sentence: *each unit of width adds one breakpoint, and each extra fold in depth doubles
them* (slide 11, ≈13:15). A sawtooth made by folding the interval $k$ times has $2^{k-1}$ teeth, and a network with few breakpoints must miss a fixed share of them (slide 12, ≈14:03).

![Slide 11 — Proof: depth allows for ‘high frequency’ constructions](../raw/images/13-depth-vs-width-transformer-bottlenecks/slide-11.png)

*Lecture 9, slide 11 — the same small block applied one to four times gives 1, 2, 4 and 8 teeth. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_09.pdf)*

**Even one layer can make the difference.** Functions that depend only on the distance from the origin are easy for three layers and need exponential width with two (slide 14, ≈16:26–17:13).

## What experiments say

| Setting | Finding | Source |
| --- | --- | --- |
| Language models | loss follows the parameter count; ratios of width to depth from about 10 to 300 perform alike; only 0 or 1 layers are clearly worse | Kaplan et al. 2020 (slide 15, ≈18:46–20:18) |
| Image classification | Wide ResNets with 40 layers beat a 1,001-layer ResNet of similar size | Zagoruyko and Komodakis 2016 (slide 16, ≈21:04) |
| Image classification | scaling depth, width and resolution together (81.1% for EfficientNet-B0) beats scaling only one (78.9 to 79.1%) | Tan and Le 2019 (slide 16, ≈21:52) |
| Tasks after pre-training | depth may matter more than perplexity suggests, on noisy plots | Tay et al. 2022 (slide 17, ≈21:52–22:37) |
| Small on-device models | deep and thin is slightly better; sharing embeddings and repeating layers saves parameters | MobileLLM (slide 18, ≈22:37–23:23) |

![Slide 15 — Depth vs width empirically](../raw/images/13-depth-vs-width-transformer-bottlenecks/slide-15.jpg)

*Lecture 9, slide 15 — left, a wide flat basin of aspect ratios; right, loss against parameters, nearly one line for models of two layers and more. [Deck](https://deep-learning-alchemy.github.io/assets/slides/lecture_09.pdf)*

The course's own model family keeps the ratio fixed: every model on the ladder from d4 to d18 has a width of 64 times its depth ([the d8 model](d8-model-organism.md#default-configuration)).

## On the course's model

The [Quiz 5 review](14-depth-width-looped-transformers-moe-quiz.md#q1-depth-against-width-at-a-fixed-parameter-count) trained seven shapes
of about d8's 34.6M parameters from scratch at learning rate .003, one seed each (Quiz 5 review, slide 3 and the quiz's answer key):

| Shape | Depth $D$ | Width $W$ | $W/D$ | Validation loss | Against d8 |
| --- | --- | --- | --- | --- | --- |
| Super wide | 1 | 1280 | 1280 | 3.4325 | +0.501 |
| $8\times$ normal ratio | 2 | 960 | 480 | 3.0771 | +0.145 |
| $2\times$ normal ratio | 5 | 640 | 128 | 2.9526 | +0.021 |
| Normal (d8) | 8 | 512 | 64 | 2.9318 | 0 |
| $\tfrac{1}{2}\times$ normal ratio | 13 | 416 | 32 | 2.9473 | +0.016 |
| $\tfrac{1}{8}\times$ normal ratio | 34 | 256 | 7.5 | 2.9587 | +0.027 |
| Super narrow | 62 | 192 | 3.1 | 3.0173 | +0.086 |

The last column is our subtraction. Near the default ratio the shape hardly matters, as in the literature above; away from it, the two
directions are not alike. "From assignment, larger regret from going too wide after a certain point", and "For a fixed parameter count,
preferable to go deeper than wider" (Quiz 5 review, slide 4): 62 layers of width 192 lose 0.09, a single layer of width 1,280 loses 0.50.
The assignment's sweep over model sizes at five ratios, from 16 to 256, shows the narrower ratios at or slightly below the wider ones at
every size (Quiz 5 review, slide 4).

![Slide 4](../raw/images/14-depth-width-looped-transformers-moe-quiz/slide-4.jpg)

*Quiz 5 review, slide 4 — loss against parameters at five width-to-depth ratios, on the course's data: at a given size the narrower (deeper) ratios are at or slightly below the wider ones. [Deck](https://deep-learning-alchemy.github.io/assets/quizzes/capacity_answer_slides.pdf)*

**Sharing layers instead.** A looped model stores fewer layers by running a shared core of blocks several times. On the course's model,
each pass that shares the core costs about 0.02 in loss (Quiz 5 review, slide 39), the model works only at the number of passes it was
trained with (Quiz 5 review, slide 6), and a looped model can be grown into a dense one halfway through training, recovering most of the
gap (Quiz 5 review, slide 9). Spending the saved parameters on experts does not make up the loss (Quiz 5 review, slide 38); see
[mixture of experts](mixture-of-experts.md#on-the-courses-model).

That holds for one pass over the data. When data is repeated, looping can win: in Chen et al. (2026) the unlooped model overfits first, the best loop count grows with compute, and looping reaches a loss of about 3.40 with 2.2 times less compute (Lecture 11, slide 57, ≈35:54–36:40). [Lecture 11](16-compression-description-length-generalization.md) explains it as more runtime at the same
[description length](minimum-description-length.md).

## Why the two disagree

The deep networks in the proofs are extremely fragile. Any noise is doubled at every fold, so the sawtooth is lost unless the parameters are exact to about one part in $2^k$ (slide 26, ≈32:35–33:21). Real networks have far simpler functions, whose complexity grows with the number of neurons and not with depth. [Realized expressivity](realized-expressivity.md) tells that story.
Depth has a second practical cost that this lecture does not repeat: very deep networks are harder to train ([signal propagation](signal-propagation.md)).

**What to do with it.** Scale depth and width together, and spend effort on the total number of parameters. If you want more parameters at the same compute, use a [mixture of experts](mixture-of-experts.md). If widening helps by more than expected, check whether it relieved the [output layer](rank-bottlenecks.md).

## Related pages

[Lecture 11](16-compression-description-length-generalization.md) · [Quiz 5 review](14-depth-width-looped-transformers-moe-quiz.md) · [Realized expressivity](realized-expressivity.md) · [Mixture of experts](mixture-of-experts.md) · [Rank bottlenecks](rank-bottlenecks.md) · [Scaling laws](scaling-laws.md) · [Residual connections](residual-connections.md) · [Signal propagation](signal-propagation.md) · [µP and width scaling](mup-and-width-scaling.md)
